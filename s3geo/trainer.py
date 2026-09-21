import time
import torch
from tqdm import tqdm
from .utils import AverageMeter
from torch.amp import autocast
import torch.nn.functional as F
from s3geo.loss.cal_loss import cal_kl_loss, cal_loss1, cal_loss2, cal_triplet_loss
from s3geo.loss.triplet_loss import Tripletloss
from s3geo.dino.make_model import DecoupledQueryPool
import torch.nn as nn
import numpy as np


def train(
    train_config,
    model,
    dataloader,
    loss_functions,
    optimizer,
    scheduler=None,
    scaler=None,
    teacher_model=None,
):

    # set model train mode
    model.train()
    
    losses = AverageMeter()
    
    # wait before starting progress bar
    time.sleep(0.1)
    
    # Zero gradients for first step
    optimizer.zero_grad(set_to_none=True)
    
    step = 1
    
    if train_config.verbose:
        bar = tqdm(dataloader, total=len(dataloader))
    else:
        bar = dataloader
    
    criterion = nn.CrossEntropyLoss()
    # triplet_loss = Tripletloss(margin=train_config.triplet_loss)
    # split_num = train_config.batch_size//train_config.sample_num

    # for loop over one epoch
    for query, reference, ids, labels in bar:
        
        if scaler:
            with autocast('cuda'):
            
                # data (batches) to device   
                query = query.to(train_config.device)
                reference = reference.to(train_config.device)
                labels = labels.to(train_config.device)

                if train_config.handcraft_model is not True:
                    features1, features2 = model(query, reference, dino=True)
                else:
                    output1, output2 = model(query, reference)

                    features_cls_1, features_cls_2 = output1[0], output2[0]
                    if len(output1) > 3:
                        features_gap1, features_gap2 = output1[3], output2[3]
                    else:
                        print(f"Warning: expected gap_features at index 3, got output length {len(output1)}")
                        features_gap1 = features_gap2 = None

                    attn_weights1 = attn_weights2 = None
                    query_features1 = query_features2 = None
                    if hasattr(train_config, 'use_decoupled_query') and train_config.use_decoupled_query:
                        # tuple layout: [cls, features, None, gap] + optional distill + [attn, queries]
                        base_len = 4
                        distill_offset = 1 if getattr(train_config, 'use_distillation', False) else 0
                        attn_idx = base_len + distill_offset
                        query_idx = base_len + distill_offset + 1

                        if len(output1) > query_idx:
                            attn_weights1 = output1[attn_idx]
                            query_features1 = output1[query_idx]
                        if len(output2) > query_idx:
                            attn_weights2 = output2[attn_idx]
                            query_features2 = output2[query_idx]

                if torch.cuda.device_count() > 1 and len(train_config.gpu_ids) > 1: 

                    loss_cls = cal_loss1(features_cls_1, labels, criterion) + cal_loss2(features_cls_2, labels, criterion)

                else:
                    loss = loss_functions["infoNCE"](features_gap1, features_gap2,
                                                                              model.logit_scale_blocks.exp())
                    
                    loss_cls = cal_loss1(features_cls_1, labels, criterion) + cal_loss2(features_cls_2, labels, criterion)
                    

                lossall = loss + loss_cls
                
                # ---- Diversity loss for DecoupledQueryPool ----
                if (hasattr(train_config, 'use_decoupled_query') and train_config.use_decoupled_query 
                    and attn_weights1 is not None and attn_weights2 is not None):
                    diversity_loss1 = DecoupledQueryPool.diversity_loss(attn_weights1)
                    diversity_loss2 = DecoupledQueryPool.diversity_loss(attn_weights2)
                    diversity_weight = getattr(train_config, 'diversity_weight', 0.1)  # default weight
                    diversity_loss_total = diversity_weight * (diversity_loss1 + diversity_loss2)
                    lossall = lossall + diversity_loss_total

                # ---- Query-level InfoNCE loss for DecoupledQueryPool ----
                if (hasattr(train_config, 'use_decoupled_query') and train_config.use_decoupled_query 
                    and query_features1 is not None and query_features2 is not None 
                    and "query_infoNCE" in loss_functions):
                    query_loss = loss_functions["query_infoNCE"](
                        query_features1, query_features2, model.logit_scale_blocks.exp()
                    )
                    query_weight = getattr(train_config, 'query_infonce_weight', 0.5)  # default weight
                    query_loss_total = query_weight * query_loss
                    lossall = lossall + query_loss_total

                # ---- Distillation from frozen CLIP teacher ------------------
                use_distill = (
                    teacher_model is not None
                    and getattr(train_config, 'use_distillation', False)
                    and "distill" in loss_functions
                )
                if use_distill:
                    distill_idx = 4  # [cls, features, None, gap, distill, ...]
                    if len(output1) > distill_idx and len(output2) > distill_idx:
                        distill_feat1 = output1[distill_idx]
                        distill_feat2 = output2[distill_idx]
                        with torch.no_grad():
                            teacher_feat1 = teacher_model(query)
                            teacher_feat2 = teacher_model(reference)

                        loss_feat = (
                            loss_functions["distill"](distill_feat1, teacher_feat1)
                            + loss_functions["distill"](distill_feat2, teacher_feat2)
                        )

                        # Relation distillation: match student pairwise similarities to the teacher
                        q_s = F.normalize(features_gap1, dim=-1)
                        g_s = F.normalize(features_gap2, dim=-1)
                        loss_rel = loss_functions["relation"](q_s, g_s, teacher_feat1, teacher_feat2)

                        distill_loss_total = train_config.distill_weight * loss_feat + train_config.relation_weight * loss_rel
                        lossall = lossall + distill_loss_total
                    else:
                        print("Warning: distillation enabled but distill_feat missing from model output")

                losses.update(lossall.item())
                
                  
            scaler.scale(lossall).backward()
            
            # Gradient clipping 
            if train_config.clip_grad:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_value_(model.parameters(), train_config.clip_grad) 
            
            # Update model parameters (weights)
            scaler.step(optimizer)
            scaler.update()

            # Zero gradients for next step
            optimizer.zero_grad()
            
            # Scheduler
            if train_config.scheduler == "polynomial" or train_config.scheduler == "cosine" or train_config.scheduler ==  "constant":
                scheduler.step()
   
        else:
        
            # data (batches) to device   
            query = query.to(train_config.device)
            reference = reference.to(train_config.device)

            # Forward pass
            features1, features2 = model(query, reference)
            if torch.cuda.device_count() > 1 and len(train_config.gpu_ids) > 1: 
                loss = loss_functions["infoNCE"](features1, features2, model.module.logit_scale.exp()) 
            else:
                loss = loss_functions["infoNCE"](features1, features2, model.logit_scale.exp()) 
            losses.update(loss.item())

            # Calculate gradient using backward pass
            loss.backward()
            
            # Gradient clipping 
            if train_config.clip_grad:
                torch.nn.utils.clip_grad_value_(model.parameters(), train_config.clip_grad)                  
            
            # Update model parameters (weights)
            optimizer.step()
            # Zero gradients for next step
            optimizer.zero_grad()
            
            # Scheduler
            if train_config.scheduler == "polynomial" or train_config.scheduler == "cosine" or train_config.scheduler ==  "constant":
                scheduler.step()
        
        
        
        if train_config.verbose:
            
            monitor = {"loss_cls": "{:.4f}".format(loss_cls.item()),
                       "loss_avg": "{:.4f}".format(losses.avg),
                       "lr" : "{:.6f}".format(optimizer.param_groups[0]['lr'])}
            
            bar.set_postfix(ordered_dict=monitor)
        
        step += 1

    if train_config.verbose:
        bar.close()

    return losses.avg


def predict(train_config, model, dataloader):
    
    model.eval()
    
    # wait before starting progress bar
    time.sleep(0.1)
    
    if train_config.verbose:
        bar = tqdm(dataloader, total=len(dataloader))
    else:
        bar = dataloader
        
    img_features_list = []
    
    ids_list = []
    with torch.no_grad():
        
        for img, ids in bar:
        
            ids_list.append(ids)
            
            with autocast('cuda'):
         
                img = img.to(train_config.device)

                if train_config.handcraft_model is not True:
                    img_feature = model(img)
                else:
                    output = model(img)
                    img_feature = output
                
            
                # normalize is calculated in fp32
                if train_config.normalize_features:
                    img_feature = F.normalize(img_feature, dim=-1)
            
            # save features in fp32 for sim calculation
            img_features_list.append(img_feature.to(torch.float32))
      
        # keep Features on GPU
        img_features = torch.cat(img_features_list, dim=0) 
        ids_list = torch.cat(ids_list, dim=0).to(train_config.device)
        
    if train_config.verbose:
        bar.close()
        
    return img_features, ids_list
import os
# Optional Hugging Face mirror (set before importing timm / transformers / huggingface_hub):
# os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import time
import math
import shutil
import sys
import torch
from dataclasses import dataclass
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from transformers import get_constant_schedule_with_warmup, get_polynomial_decay_schedule_with_warmup, get_cosine_schedule_with_warmup

from s3geo.dataset.university import U1652DatasetEval, U1652DatasetTrain, get_transforms
from s3geo.utils import setup_system, Logger
from s3geo.trainer import train
from s3geo.evaluate.university import evaluate
from s3geo.loss.loss import InfoNCE, QueryInfoNCE
from s3geo.loss.blocks_infoNCE import blocks_InfoNCE
from s3geo.loss.blocks_mse import blocks_mse


from s3geo.model import TimmModel
from s3geo.distillation import CLIPTeacher, DistillationLoss, RelationDistillationLoss



@dataclass
class Configuration:
    
    model: str = 'vit_large_patch16_dinov3.lvd1689m'

    # Backbone weights: 'hf' (Hugging Face via timm) | 'modelscope' | local path
    dino_pretrained: str = 'hf'
    # dino_pretrained: str = 'modelscope'
    # dino_pretrained: str = '~/.cache/dinov3/vit_large_patch16_dinov3.lvd1689m.timm.safetensors'

    # Override model image size
    img_size: int = 512  # DINOv3 patch16: must be divisible by 16
    
    # Training 
    mixed_precision: bool = True
    custom_sampling: bool = True         # use custom sampling instead of random
    seed = 1
    epochs: int = 1
    batch_size: int = 32                # keep in mind real_batch_size = 2 * batch_size
    verbose: bool = True
    gpu_ids: tuple = (0,)           # GPU ids for training
    
    # Eval
    batch_size_eval: int = 64
    eval_every_n_epoch: int = 1          # eval every n Epoch
    normalize_features: bool = True
    eval_gallery_n: int = -1             # -1 for all or int

    # Optimizer 
    clip_grad = 100.                     # None | float
    decay_exclue_bias: bool = False
    grad_checkpointing: bool = False     # Gradient Checkpointing
    
    # Loss
    label_smoothing: float = 0.1
    
    # Learning Rate

    lr: float = 0.0005                 # 1 * 10^-4 for ViT | 1 * 10^-1 for CNN
    scheduler: str = "cosine"           # "polynomial" | "cosine" | "constant" | None
    warmup_epochs: int = 0.1
    lr_end: float = 0.0001               #  only for "polynomial"
    
    # Dataset
    dataset: str = 'D2S'           # 'D2S' | 'S2D'
    data_folder: str = "./data/SUES200"
    
    # Augment Images
    prob_flip: float = 0.5              # flipping the sat image and drone image simultaneously
    
    # Savepath for model checkpoints
    model_path: str = "./checkpoints"
    
    # Eval before training
    zero_shot: bool = False
    
    # Checkpoint to start from
    checkpoint_start = None
  
    # set num_workers to 0 if on Windows
    num_workers: int = 0 if os.name == 'nt' else 4 
    
    # train on GPU if available
    device: str = 'cuda:0' if torch.cuda.is_available() else 'cpu' 
    
    # for better performance
    cudnn_benchmark: bool = True
    
    # make cudnn deterministic
    cudnn_deterministic: bool = False

    # use timm models
    timm_use: bool = True

    # handcraft model
    handcraft_model: bool = True
    views: int = 2
    nclasses: int = 200
    block: int = 3
    triplet_loss: float = 0.3
    resnet: bool = False
    sample_num: float = 1

    # -------------------------------------------------------------------------
    # Feature-level distillation from a frozen CLIP teacher
    # -------------------------------------------------------------------------
    use_distillation: bool = True
    distill_weight:   float = 0.5      # λ1: point-wise feature distillation
    relation_weight:  float = 1.0      # λ2: relation (ranking) distillation
    relation_temp:    float = 0.1      # τ for softmax in relation distillation

    # CLIP teacher: 'openai' (OpenAI CDN) | 'hf' (Hugging Face) | local .pt path
    clip_model_name:  str = 'ViT-L-14-336'
    clip_pretrained:  str = 'openai'
    # clip_pretrained:  str = '~/.cache/clip/ViT-L-14-336px.pt'
    clip_image_size:  int = 336        # input resolution for ViT-L-14-336
    clip_dim:         int = 768        # output dim of ViT-L/14

    # -------------------------------------------------------------------------
    # DecoupledQueryPool settings
    # -------------------------------------------------------------------------
    use_decoupled_query: bool = True     # enable DecoupledQueryPool for part features
    num_queries:         int  = 4        # number of learnable queries
    query_nhead:         int  = 8        # number of attention heads in cross-attention
    diversity_weight:    float = 0.1     # weight for diversity loss
    query_infonce_weight: float = 0.5    # weight for query-level InfoNCE loss

    # sues200
    altitude: int = 300 # "150|200|250|300"



#-----------------------------------------------------------------------------#
# Train Config                                                                #
#-----------------------------------------------------------------------------#

config = Configuration() 

if config.dataset == 'D2S':
    config.query_folder_train = f'./data/SUES-200-512x512/train/{config.altitude}/satellite'
    config.gallery_folder_train = f'./data/SUES-200-512x512/train/{config.altitude}/drone'
    config.query_folder_test = f'./data/SUES-200-512x512/test/{config.altitude}/query_drone'
    config.gallery_folder_test = f'./data/SUES-200-512x512/test/{config.altitude}/gallery_satellite'
elif config.dataset == 'S2D':
    config.query_folder_train = f'./data/SUES-200-512x512/train/{config.altitude}/satellite'
    config.gallery_folder_train = f'./data/SUES-200-512x512/train/{config.altitude}/drone'
    config.query_folder_test = f'./data/SUES-200-512x512/test/{config.altitude}/query_satellite'
    config.gallery_folder_test = f'./data/SUES-200-512x512/test/{config.altitude}/gallery_drone'


if __name__ == '__main__':

    model_path = "{}/{}/{}".format(config.model_path,
                                   config.model,
                                   time.strftime("%m%d%H%M%S"))

    if not os.path.exists(model_path):
        os.makedirs(model_path)
    shutil.copyfile(os.path.basename(__file__), "{}/train.py".format(model_path))

    # Redirect print to both console and log file
    sys.stdout = Logger(os.path.join(model_path, 'log.txt'))

    setup_system(seed=config.seed,
                 cudnn_benchmark=config.cudnn_benchmark,
                 cudnn_deterministic=config.cudnn_deterministic)

    #-----------------------------------------------------------------------------#
    # Model                                                                       #
    #-----------------------------------------------------------------------------#
    
    if config.handcraft_model is not True:
        print("\nModel: {}".format(config.model))
        model = TimmModel(config.model,
                          pretrained=True,
                          img_size=config.img_size)
    elif "dinov2" in config.model or "dinov3" in config.model:
        model = TimmModel(config)
        print("\nModel:{}".format("adjust model: handcraft " + ("dinov3" if "dinov3" in config.model else "dinov2")))
    elif "eva02" in config.model:
        model = TimmModel(config)
        print("\nModel:{}".format("adjust model: handcraft eva02"))
                          
    data_config = model.get_config()
    print(data_config)
    mean = data_config["mean"]
    std = data_config["std"]
    img_size = (config.img_size, config.img_size)
    
    # Activate gradient checkpointing
    if config.grad_checkpointing:
        model.set_grad_checkpointing(True)
    
    # Load pretrained Checkpoint    
    if config.checkpoint_start is not None:  
        print("Start from:", config.checkpoint_start)
        model_state_dict = torch.load(config.checkpoint_start)  
        model.load_state_dict(model_state_dict, strict=False)     

    # Data parallel
    print("GPUs available:", torch.cuda.device_count())  
    if torch.cuda.device_count() > 1 and len(config.gpu_ids) > 1:
        model = torch.nn.DataParallel(model, device_ids=config.gpu_ids)
            
    # Model to device   
    model = model.to(config.device)

    print("\nImage Size Query:", img_size)
    print("Image Size Ground:", img_size)
    print("Mean: {}".format(mean))
    print("Std:  {}\n".format(std)) 


    #-----------------------------------------------------------------------------#
    # DataLoader                                                                  #
    #-----------------------------------------------------------------------------#

    # Transforms
    val_transforms, train_sat_transforms, train_drone_transforms = get_transforms(img_size, mean=mean, std=std)
                                                                                                                                 
    # Train
    train_dataset = U1652DatasetTrain(query_folder=config.query_folder_train,
                                      gallery_folder=config.gallery_folder_train,
                                      transforms_query=train_sat_transforms,
                                      transforms_gallery=train_drone_transforms,
                                      prob_flip=config.prob_flip,
                                      shuffle_batch_size=config.batch_size,
                                      )
    
    train_dataloader = DataLoader(train_dataset,
                                  batch_size=config.batch_size,
                                  num_workers=config.num_workers,
                                  shuffle=not config.custom_sampling,
                                  pin_memory=True)
    
    # Reference Satellite Images
    query_dataset_test = U1652DatasetEval(data_folder=config.query_folder_test,
                                               mode="query",
                                               transforms=val_transforms,
                                               )
    
    query_dataloader_test = DataLoader(query_dataset_test,
                                       batch_size=config.batch_size_eval,
                                       num_workers=config.num_workers,
                                       shuffle=False,
                                       pin_memory=True)
    
    # Query Ground Images Test
    gallery_dataset_test = U1652DatasetEval(data_folder=config.gallery_folder_test,
                                               mode="gallery",
                                               transforms=val_transforms,
                                               sample_ids=query_dataset_test.get_sample_ids(),
                                               gallery_n=config.eval_gallery_n,
                                               )
    
    gallery_dataloader_test = DataLoader(gallery_dataset_test,
                                       batch_size=config.batch_size_eval,
                                       num_workers=config.num_workers,
                                       shuffle=False,
                                       pin_memory=True)
    
    print("Query Images Test:", len(query_dataset_test))
    print("Gallery Images Test:", len(gallery_dataset_test))
    
    #-----------------------------------------------------------------------------#
    # Teacher model (CLIP) for feature distillation                              #
    #-----------------------------------------------------------------------------#

    teacher_model = None
    if config.use_distillation:
        print("\n{}[{}]{}".format(30*"-", "CLIP Teacher", 30*"-"))
        print(f"  model : {config.clip_model_name}")
        print(f"  pretrained : {config.clip_pretrained}")
        teacher_model = CLIPTeacher(
            model_name=config.clip_model_name,
            pretrained=config.clip_pretrained,
            clip_image_size=config.clip_image_size,
        )
        teacher_model = teacher_model.to(config.device)
        teacher_model.eval()
        print(f"  CLIP output dim : {teacher_model.output_dim}")

    #-----------------------------------------------------------------------------#
    # Loss                                                                        #
    #-----------------------------------------------------------------------------#

    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    loss_fn1 = InfoNCE(loss_function=loss_fn,
                            device=config.device,
                            )

    loss_fn2 = blocks_InfoNCE(loss_function=loss_fn, device=config.device)
    
    # QueryInfoNCE for decoupled query features
    loss_fn3 = QueryInfoNCE(loss_function=loss_fn, device=config.device)

    loss_functions = {"infoNCE": loss_fn1, "blocks_infoNCE": loss_fn2, "query_infoNCE": loss_fn3}

    if config.use_distillation:
        loss_functions["distill"]   = DistillationLoss()
        loss_functions["relation"]  = RelationDistillationLoss(
            temperature=config.relation_temp
        )



    if config.mixed_precision:
        scaler = GradScaler(init_scale=2.**10)
    else:
        scaler = None
        
    #-----------------------------------------------------------------------------#
    # optimizer                                                                   #
    #-----------------------------------------------------------------------------#

    if config.decay_exclue_bias:
        param_optimizer = list(model.named_parameters())
        no_decay = ["bias", "LayerNorm.bias"]
        optimizer_parameters = [
            {
                "params": [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)],
                "weight_decay": 0.01,
            },
            {
                "params": [p for n, p in param_optimizer if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(optimizer_parameters, lr=config.lr)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)


    #-----------------------------------------------------------------------------#
    # Scheduler                                                                   #
    #-----------------------------------------------------------------------------#

    train_steps = len(train_dataloader) * config.epochs
    warmup_steps = len(train_dataloader) * config.warmup_epochs
       
    if config.scheduler == "polynomial":
        print("\nScheduler: polynomial - max LR: {} - end LR: {}".format(config.lr, config.lr_end))  
        scheduler = get_polynomial_decay_schedule_with_warmup(optimizer,
                                                              num_training_steps=train_steps,
                                                              lr_end = config.lr_end,
                                                              power=1.5,
                                                              num_warmup_steps=warmup_steps)
        
    elif config.scheduler == "cosine":
        print("\nScheduler: cosine - max LR: {}".format(config.lr))   
        scheduler = get_cosine_schedule_with_warmup(optimizer,
                                                    num_training_steps=train_steps,
                                                    num_warmup_steps=warmup_steps)
        
    elif config.scheduler == "constant":
        print("\nScheduler: constant - max LR: {}".format(config.lr))   
        scheduler =  get_constant_schedule_with_warmup(optimizer,
                                                       num_warmup_steps=warmup_steps)
           
    else:
        scheduler = None
        
    print("Warmup Epochs: {} - Warmup Steps: {}".format(str(config.warmup_epochs).ljust(2), warmup_steps))
    print("Train Epochs:  {} - Train Steps:  {}".format(config.epochs, train_steps))
        
        
    #-----------------------------------------------------------------------------#
    # Zero Shot                                                                   #
    #-----------------------------------------------------------------------------#
    if config.zero_shot:
        print("\n{}[{}]{}".format(30*"-", "Zero Shot", 30*"-"))  

        r1_test = evaluate(
            config=config,
            model=model,
            query_loader=query_dataloader_test,
            gallery_loader=gallery_dataloader_test,
            ranks=[1, 5, 10],
            step_size=1000,
            cleanup=True,
        )
                
    #-----------------------------------------------------------------------------#
    # Shuffle                                                                     #
    #-----------------------------------------------------------------------------#            
    if config.custom_sampling:
        train_dataloader.dataset.shuffle()
            
    #-----------------------------------------------------------------------------#
    # Train                                                                       #
    #-----------------------------------------------------------------------------#
    start_epoch = 0   
    best_score = 0
    

    for epoch in range(1, config.epochs+1):
        
        print("\n{}[Epoch: {}]{}".format(30*"-", epoch, 30*"-"))
        

        train_loss = train(config,
                           model,
                           dataloader=train_dataloader,
                           loss_functions=loss_functions,
                           optimizer=optimizer,
                           scheduler=scheduler,
                           scaler=scaler,
                           teacher_model=teacher_model)
        
        print("Epoch: {}, Train Loss = {:.3f}, Lr = {:.6f}".format(epoch,
                                                                   train_loss,
                                                                   optimizer.param_groups[0]['lr']))
        
        # evaluate
        if (epoch % config.eval_every_n_epoch == 0 and epoch != 0) or epoch == config.epochs:
        
            print("\n{}[{}]{}".format(30*"-", "Evaluate", 30*"-"))
        
            r1_test = evaluate(
                config=config,
                model=model,
                query_loader=query_dataloader_test,
                gallery_loader=gallery_dataloader_test,
                ranks=[1, 5, 10],
                step_size=1000,
                cleanup=True,
            )
                
            if r1_test > best_score:

                best_score = r1_test

                if torch.cuda.device_count() > 1 and len(config.gpu_ids) > 1:
                    torch.save(model.module.state_dict(), '{}/weights_e{}_{:.4f}.pth'.format(model_path, epoch, r1_test))
                else:
                    torch.save(model.state_dict(), '{}/weights_e{}_{:.4f}.pth'.format(model_path, epoch, r1_test))

    if torch.cuda.device_count() > 1 and len(config.gpu_ids) > 1:
        torch.save(model.module.state_dict(), '{}/weights_end.pth'.format(model_path))
    else:
        torch.save(model.state_dict(), '{}/weights_end.pth'.format(model_path))            
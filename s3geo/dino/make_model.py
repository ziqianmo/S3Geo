import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.nn.functional as F
from timm.models import create_model
import numpy as np
from torch.nn import init
from torch.nn.parameter import Parameter
from torch import cosine_similarity
from s3geo.Utils import init
import math
import timm
from s3geo.dino.weights import create_dino_backbone


# ---------------------------------------------------------------------------
# Distillation projection head
# ---------------------------------------------------------------------------
class DistillProjection(nn.Module):
    """
    Projects student GAP features into the teacher (CLIP) feature space.
    Architecture: Linear → GELU → Linear → LayerNorm
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        hidden = in_dim // 2
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(x), dim=-1)


class ClassBlock(nn.Module):
    def __init__(self, input_dim, class_num, droprate, relu=False, bnorm=True, num_bottleneck=512, linear=True,
                 return_f=False):
        super(ClassBlock, self).__init__()
        self.return_f = return_f
        add_block = []
        if linear:
            add_block += [nn.Linear(input_dim, num_bottleneck)]
        else:
            num_bottleneck = input_dim
        if bnorm:
            add_block += [nn.BatchNorm1d(num_bottleneck)]
        if relu:
            add_block += [nn.LeakyReLU(0.1)]
        if droprate > 0:
            add_block += [nn.Dropout(p=droprate)]
        add_block = nn.Sequential(*add_block)
        add_block.apply(weights_init_kaiming)

        classifier = []
        classifier += [nn.Linear(num_bottleneck, class_num)]
        classifier = nn.Sequential(*classifier)
        classifier.apply(weights_init_classifier)

        self.add_block = add_block
        self.classifier = classifier

    def forward(self, x):
        x = self.add_block(x)
        if self.training:
            if self.return_f:
                f = x
                x = self.classifier(x)
                return x, f
            else:
                x = self.classifier(x)
                return x
        else:
            return x


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)

    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight.data, std=0.001)
        nn.init.constant_(m.bias.data, 0.0)



class DecoupledQueryPool(nn.Module):
    """
    Learnable queries + cross-attention to pool multiple decoupled tokens from patch tokens.
    Input:  patch tokens [B, N, D]
    Output: query tokens [B, Q, D], attention weights [B, Q, N] (avg over heads)
    """
    def __init__(self, in_dim=1024, num_queries=4, nhead=8, ffn_ratio=2, attn_dropout=0.0, proj_dropout=0.0):
        super().__init__()
        self.num_queries = num_queries
        self.in_dim = in_dim

        # Learnable queries (Q, D)
        self.queries = nn.Parameter(torch.empty(1, num_queries, in_dim))
        nn.init.trunc_normal_(self.queries, std=0.02)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=in_dim,
            num_heads=nhead,
            dropout=attn_dropout,
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(in_dim)
        self.norm2 = nn.LayerNorm(in_dim)

        hidden = int(in_dim * ffn_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(proj_dropout),
            nn.Linear(hidden, in_dim),
            nn.Dropout(proj_dropout),
        )

        # Optional residual gate on the cross-attention residual
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, patch_tokens: torch.Tensor, return_attn: bool = True):
        """
        patch_tokens: [B, N, D]
        """
        B, N, D = patch_tokens.shape
        q = self.queries.expand(B, -1, -1)  # [B, Q, D]

        # PyTorch returns head-averaged attn_weights: [B, Q, N]
        attn_out, attn_weights = self.cross_attn(query=q, key=patch_tokens, value=patch_tokens)

        out = self.norm1(q + self.gamma * attn_out)
        out = self.norm2(out + self.mlp(out))

        if return_attn:
            return out, attn_weights
        return out, None

    @staticmethod
    def diversity_loss(attn_weights: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """
        Encourage different queries to attend to different regions.
        attn_weights: [B, Q, N] (already softmaxed inside MHA)
        L_div = || A A^T - I ||_F
        """
        B, Q, N = attn_weights.shape
        A = attn_weights / (attn_weights.sum(dim=-1, keepdim=True) + eps)  # [B, Q, N] re-normalize safe
        # [B, Q, Q]
        gram = torch.bmm(A, A.transpose(1, 2))
        I = torch.eye(Q, device=attn_weights.device).unsqueeze(0).expand(B, -1, -1)
        return ((gram - I) ** 2).mean()
    



class build_dino(nn.Module):
    def __init__(
        self,
        config,
        num_classes,
        block=4,
        return_f=False,
        resnet=False,
        use_distillation=False,
        use_decoupled_query=False,
        num_queries=None,
        query_nhead=8,
        clip_dim=768,
    ):
        super(build_dino, self).__init__()
        self.return_f = return_f
        self.in_planes = 1024  # large=1024, base=768, small=384

        model_name = config.model
        self.is_dinov3 = 'dinov3' in model_name

        self.model = create_dino_backbone(
            model_name,
            getattr(config, 'dino_pretrained', 'hf'),
        )
        self.model = self.model.eval()

        # DINOv3: num_prefix_tokens = 5 (1 cls + 4 register tokens)
        if self.is_dinov3:
            self.num_prefix_tokens = getattr(self.model, 'num_prefix_tokens', 5)

        self.num_classes = num_classes
        self.classifier1 = ClassBlock(self.in_planes, num_classes, 0.5, return_f=return_f)
        self.block = block

        # for i in range(self.block):
        #     name = 'classifier_heat' + str(i + 1)
        #     setattr(self, name, ClassBlock(self.in_planes, num_classes, 0.5, return_f=self.return_f))

        # Distillation projection head — only allocated when requested
        self.use_distillation = use_distillation
        if use_distillation:
            self.distill_proj = DistillProjection(self.in_planes, clip_dim)

        # DecoupledQueryPool — only allocated when requested
        self.use_decoupled_query = use_decoupled_query
        if use_decoupled_query:
            if num_queries is None:
                num_queries = 4  # default value
            self.decoupled_query_pool = DecoupledQueryPool(
                in_dim=self.in_planes,
                num_queries=num_queries,
                nhead=query_nhead,
                ffn_ratio=2,
                attn_dropout=0.0,
                proj_dropout=0.1
            )
            print(f"DecoupledQueryPool initialized with {num_queries} queries, {query_nhead} heads")




    def forward(self, x):

        if self.is_dinov3:
            # ====== DINOv3: RoPE + register tokens ======
            # 1. patch embedding → [B, H, W, C]
            x_patch = self.model.patch_embed(x)

            # 2. prepend cls + 4 register tokens; compute rotary pos embed
            vit_features, rot_pos_embed = self.model._pos_embed(x_patch)
            vit_features = self.model.norm_pre(vit_features)

            # 3. 冻结前 N-2 块 (need to pass rope to each block)
            with torch.no_grad():
                for blk in self.model.blocks[:-2]:
                    vit_features = blk(vit_features, rope=rot_pos_embed)
            vit_features = vit_features.detach()

            # 4. 训练后 2 块
            for blk in self.model.blocks[-2:]:
                vit_features = blk(vit_features, rope=rot_pos_embed)

            vit_features = self.model.norm(vit_features)

            # 5. 提取特征: cls at [0], skip register tokens [1:5], patches from [5:]
            cls_feature = vit_features[:, 0]
            part_features = vit_features[:, self.num_prefix_tokens:]
            gap_features = part_features.mean(dim=1)

        else:
            # ====== DINOv2: absolute pos_embed, no register tokens ======
            # 1. 获取 patch 嵌入
            vit_features = self.model.patch_embed(x)

            # 2. 添加分类 token
            cls_token = self.model.cls_token.expand(vit_features.size(0), -1, -1)
            vit_features = torch.cat((cls_token, vit_features), dim=1)

            # 3. 添加位置嵌入
            vit_features = vit_features + self.model.pos_embed

            # 4. 冻结前几个块
            with torch.no_grad():
                for blk in self.model.blocks[:-2]:
                    vit_features = blk(vit_features)
            vit_features = vit_features.detach()

            # 5. 训练后两个块
            for blk in self.model.blocks[-2:]:
                vit_features = blk(vit_features)

            cls_feature = vit_features[:, 0]
            part_features = vit_features[:, 1:]
            gap_features = part_features.mean(dim=1)
        
        # DecoupledQueryPool processing
        attn_weights = None
        query_features = None
        if self.use_decoupled_query and self.training:
            # 对 part_features 使用 DecoupledQueryPool
            query_features, attn_weights = self.decoupled_query_pool(part_features, return_attn=True)
            # 可以选择用 query_features 替代或增强 gap_features
            # gap_features = query_features.mean(dim=1)  # [B, Q, D] -> [B, D]

        transformer_feature = self.classifier1(cls_feature)
        # heat_result = self.get_heatmap_pool(part_features)

        # y = self.part_classifier(self.block, heat_result, cls_name='classifier_heat')


        # -- Training
        if self.training:
            # y = y + [transformer_feature]
            y = [transformer_feature]
            if self.return_f:  # return_f是triplet loss的设置，0.3
                cls, features = [], []
                for i in y:
                    cls.append(i[0])
                    features.append(i[1])
                
                # 根据是否启用蒸馏和解耦查询返回不同的元组长度
                output = [cls, features, None, gap_features]
                
                if self.use_distillation:
                    # distill_feat: [B, clip_dim], L2-normalised
                    distill_feat = self.distill_proj(gap_features)
                    output.append(distill_feat)
                
                if self.use_decoupled_query:
                    # 添加 attention weights 用于 diversity loss 和 query_features 用于块级对比损失
                    output.append(attn_weights)
                    output.append(query_features)
                
                return tuple(output)
            
            else:
                # 不返回 features 的情况
                output = [y]
                if self.use_decoupled_query:
                    output.append(attn_weights)
                    output.append(query_features)
                return tuple(output) if self.use_decoupled_query else y

        # -- Eval
        else:
            pass

        return gap_features
    
    def get_heatmap_pool(self, part_features, add_global=False, otherbranch=False):
        heatmap = torch.mean(part_features,dim=-1)
        size = part_features.size(1)
        arg = torch.argsort(heatmap, dim=1, descending=True)
        x_sort = [part_features[i, arg[i], :] for i in range(part_features.size(0))]
        x_sort = torch.stack(x_sort, dim=0)

        split_each = size / self.block
        split_list = [int(split_each) for i in range(self.block - 1)]
        split_list.append(size - sum(split_list))
        split_x = x_sort.split(split_list, dim=1)

        split_list = [torch.mean(split, dim=1) for split in split_x]
        part_featuers_ = torch.stack(split_list, dim=2)
        if add_global:
            global_feat = torch.mean(part_features, dim=1).view(part_features.size(0), -1, 1).expand(-1, -1, self.block)
            part_featuers_ = part_featuers_ + global_feat
        if otherbranch:
            otherbranch_ = torch.mean(torch.stack(split_list[1:], dim=2), dim=-1)
            return part_featuers_, otherbranch_
        return part_featuers_

    def part_classifier(self, block, x, cls_name='classifier_heat'):
        part = {}
        predict = {}
        for i in range(block):
            part[i] = x[:, :, i].view(x.size(0), -1)
            name = cls_name + str(i + 1)
            c = getattr(self, name)
            predict[i] = c(part[i])
        y = []
        for i in range(block):
            y.append(predict[i])
        if not self.training:
            return torch.stack(y, dim=2)
        return y




def make_dino_model(
    config,
    num_class,
    block=4,
    return_f=False,
    resnet=False,
    use_distillation=False,
    use_decoupled_query=False,
    num_queries=None,
    query_nhead=8,
    clip_dim=768,
):
    backbone_name = 'dinov3' if 'dinov3' in config.model else 'dinov2'
    print(f'===========building {backbone_name}===========')
    model = build_dino(
        config,
        num_class,
        block=block,
        return_f=return_f,
        resnet=resnet,
        use_distillation=use_distillation,
        use_decoupled_query=use_decoupled_query,
        num_queries=num_queries,
        query_nhead=query_nhead,
        clip_dim=clip_dim,
    )
    return model

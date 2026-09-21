import torch
import timm
import numpy as np
import torch.nn as nn
from s3geo.dino.make_model import make_dino_model


class TimmModel(nn.Module):

    def __init__(self, config):
                
        super(TimmModel, self).__init__()
        
        self.img_size = config.img_size
        
        self.model = make_dino_model(
            config,
            num_class=config.nclasses,
            block=config.block,
            return_f=getattr(config, 'triplet_loss', 0.0) > 0,
            resnet=False,
            use_distillation=getattr(config, 'use_distillation', False),
            use_decoupled_query=getattr(config, 'use_decoupled_query', False),
            num_queries=getattr(config, 'num_queries', 4),
            query_nhead=getattr(config, 'query_nhead', 8),
            clip_dim=getattr(config, 'clip_dim', 768),
        )
        
        # Temperature for contrastive logits
        self.logit_scale = torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.logit_scale_blocks = torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def get_config(self,):
        data_config = timm.data.resolve_model_data_config(self.model)
        return data_config
    
    def set_grad_checkpointing(self, enable=True):
        self.model.set_grad_checkpointing(enable)
        
    def forward(self, x1, x2=None, dino=False):
        """
        Encode one view (`x1`) or a query–gallery pair (`x1`, `x2`).
        """
        if x2 is not None:
            y1 = self.model(x1)
            y2 = self.model(x2)
            return y1, y2
        else:
            y1 = self.model(x1)
            return y1

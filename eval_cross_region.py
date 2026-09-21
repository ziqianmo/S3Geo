import os
# Optional Hugging Face mirror (set before importing timm / huggingface_hub):
# os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from dataclasses import dataclass
from torch.utils.data import DataLoader

from s3geo.dataset.university import U1652DatasetEval, get_transforms
from s3geo.evaluate.university import evaluate
from s3geo.model import TimmModel


@dataclass
class Configuration:

    model: str = 'vit_large_patch16_dinov3.lvd1689m'  # keep in sync with training

    # Backbone weights: 'hf' | 'modelscope' | local path  (same as training)
    dino_pretrained: str = 'hf'
    # dino_pretrained: str = 'modelscope'
    # dino_pretrained: str = '~/.cache/dinov3/vit_large_patch16_dinov3.lvd1689m.timm.safetensors'
    
    # Override model image size (must be divisible by patch size 16 for DINOv3)
    img_size: int = 512  # DINOv3 patch16: must be divisible by 16
    
    # Evaluation
    batch_size: int = 64
    verbose: bool = True
    gpu_ids: tuple = (0,)
    normalize_features: bool = True
    eval_gallery_n: int = -1             # -1 for all or int
    
    # Dataset
    dataset: str = 'S2D'           # 'D2S' | 'S2D'
    data_folder: str = "./data/SUES200"
    
    # Checkpoint to start from
    checkpoint_start = './checkpoints/weights_end.pth'
  
    # set num_workers to 0 if on Windows
    num_workers: int = 0 if os.name == 'nt' else 4 
    
    # train on GPU if available
    device: str = 'cuda:0' if torch.cuda.is_available() else 'cpu' 

    handcraft_model: bool = True
    views: int = 2
    nclasses: int = 200
    block: int = 3
    triplet_loss: float = 0.3
    resnet: bool = False
    sample_num: float = 1

    # -------------------------------------------------------------------------
    # DecoupledQueryPool settings (must match training config)
    # -------------------------------------------------------------------------
    use_decoupled_query: bool = True     # enable DecoupledQueryPool for part features
    num_queries:         int  = 4        # number of learnable queries
    query_nhead:         int  = 8        # number of attention heads in cross-attention
    
    # -------------------------------------------------------------------------
    # Feature-level distillation settings (must match training config)
    # -------------------------------------------------------------------------
    use_distillation: bool = True
    clip_dim:         int = 768        # output dim of ViT-L/14

    # CLIP teacher layout (must match training; weights are not loaded at eval)
    clip_model_name:  str = 'ViT-L-14-336'
    clip_pretrained:  str = 'openai'
    # clip_pretrained:  str = '~/.cache/clip/ViT-L-14-336px.pt'
    clip_image_size:  int = 336

    # sues200
    altitude: int = 300 # "150|200|250|300"
    

#-----------------------------------------------------------------------------#
# Config                                                                      #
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

    #-----------------------------------------------------------------------------#
    # Model                                                                       #
    #-----------------------------------------------------------------------------#
        
    print("\nModel: {}".format(config.model))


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
    

    # load pretrained Checkpoint    
    if config.checkpoint_start is not None:  
        print("Start from:", config.checkpoint_start)
        model_state_dict = torch.load(config.checkpoint_start)  
        
        # 跨域迁移：过滤掉分类器层的权重，只加载特征提取部分
        # University-1652 (701类) -> SUES-200 (200类)
        filtered_state_dict = {}
        classifier_keys = []
        
        for key, value in model_state_dict.items():
            if 'classifier' in key:
                classifier_keys.append(key)
                print(f"  Skipping classifier layer: {key} (shape: {value.shape})")
            else:
                filtered_state_dict[key] = value
        
        print(f"  Filtered out {len(classifier_keys)} classifier parameters")
        print(f"  Loading {len(filtered_state_dict)} feature extraction parameters")
        
        # 只加载特征提取部分，分类器将使用随机初始化的权重
        missing_keys, unexpected_keys = model.load_state_dict(filtered_state_dict, strict=False)
        
        if missing_keys:
            print(f"  Missing keys (will use random initialization): {len(missing_keys)}")
            for key in missing_keys:
                if 'classifier' in key:
                    print(f"    - {key} (classifier layer - expected)")
        
        if unexpected_keys:
            print(f"  Unexpected keys: {unexpected_keys}")
            
        print("  Cross-domain transfer: University-1652 features -> SUES-200 classifier")     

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
                                                                                                                                 
    
    # Reference Satellite Images
    query_dataset_test = U1652DatasetEval(data_folder=config.query_folder_test,
                                               mode="query",
                                               transforms=val_transforms,
                                               )
    
    query_dataloader_test = DataLoader(query_dataset_test,
                                       batch_size=config.batch_size,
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
                                       batch_size=config.batch_size,
                                       num_workers=config.num_workers,
                                       shuffle=False,
                                       pin_memory=True)
    
    print("Query Images Test:", len(query_dataset_test))
    print("Gallery Images Test:", len(gallery_dataset_test))

    print("\n{}[{}]{}".format(30*"-", "SUES-200", 30*"-"))  

    r1_test = evaluate(
        config=config,
        model=model,
        query_loader=query_dataloader_test,
        gallery_loader=gallery_dataloader_test,
        ranks=[1, 5, 10],
        step_size=1000,
        cleanup=True,
    )
 

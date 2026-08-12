
class args():

    # training args
    # epochs = 3 #"number of training epochs, default is 2"
    
    epochs = 40
    batch_size = 1
    # R2T-Fusion training split: 1600 image pairs x 5 texts = 8000 samples.
    trainNumber = 1600

    
    HEIGHT = 256
    WIDTH = 256
    PATCH_SIZE = 128;
    # PATCH_STRIDE = 4;
    PATCH_STRIDE = 16;

    save_model_dir = "runs/r2t_fusion/models"
    save_loss_dir = "runs/r2t_fusion/loss"

    image_size = 256 
    cuda = 1 #"set it to 1 for running on GPU, 0 for CPU"

    lr = 1e-4 #"learning rate, default is 1e-4"
    lr_light = 1e-4  # "learning rate, default is 0.001"
    log_loss_interval = 200 #"number of images after which the training loss is logged, default is 500"
    # log_model_interval = 100
    log_model_interval = 1000
    
    device = 0;

    # Legacy path retained for old scripts. The training entry point ignores it
    # and requires explicit --init-checkpoint/--resume-checkpoint.
    model_path_gray = None
    

import os
import re
from os import listdir, mkdir, sep
from os.path import join, exists, splitext
import random
import numpy as np
import torch
from torch import nn
from PIL import Image
from torch.autograd import Variable
from args_fusion import args
import cv2    
import torch.nn.functional as F
import matplotlib as mpl
from torchvision import datasets, transforms

#./images/IV_images
#./images/IV_images
def getTranImagePatches(prepath):
    patchesIR = [];
    patchesVIS = [];
    picIdx = 0;
    for idx in range(0+1,21+1):
        print("Decomposing"+str(idx)+"-th images...");
        imageIR = cv2.imread(prepath+'/IR'+str(idx)+'.png', cv2.IMREAD_GRAYSCALE)        
        imageVIS = cv2.imread(prepath+'/VIS'+str(idx)+'.png', cv2.IMREAD_GRAYSCALE)        
        h = imageIR.shape[0];
        w = imageIR.shape[1];
        print(str(h)+","+str(w));
        for i in range(0,h-args.PATCH_SIZE+1,args.PATCH_STRIDE):
            for j in range(0,w-args.PATCH_SIZE+1,args.PATCH_STRIDE):
                picIdx+=1;
                patchImageIR = imageIR[i:i+args.PATCH_SIZE,j:j+args.PATCH_SIZE];
                patchImageVIS = imageVIS[i:i+args.PATCH_SIZE,j:j+args.PATCH_SIZE];
                cv2.imwrite('./images/IV_patches/IR'+str(picIdx)+'.png', patchImageIR)
                cv2.imwrite('./images/IV_patches/VIS'+str(picIdx)+'.png', patchImageVIS)
    return patchesIR,patchesVIS;

def gradient2(x):
    dim = x.shape;
    if (args.cuda):
        x = x.cuda(int(args.device));
    kernel = [[0.,1.,0.],[1.,-4.,1.],[0.,1.,0.]];
    #kernel = [[1 / 8, 1 / 8, 1 / 8], [1 / 8, -1, 1 / 8], [1 / 8, 1 / 8, 1 / 8]];
    kernel = torch.FloatTensor(kernel).unsqueeze(0).unsqueeze(0)
    kernel = kernel.repeat(dim[1],dim[1],1,1);
    weight = nn.Parameter(data=kernel,requires_grad=False);
    if (args.cuda):
        weight = weight.cuda(int(args.device));
    gradMap = F.conv2d(x,weight=weight,stride=1,padding=1);
    #showTensor(gradMap);
    return gradMap;     
    
def gradient(x):
    dim = x.shape;
    if (args.cuda):
        x = x.cuda(int(args.device));
    #kernel = [[0.,1.,0.],[1.,-4.,1.],[0.,1.,0.]];
    kernel = [[1 / 8, 1 / 8, 1 / 8], [1 / 8, -1, 1 / 8], [1 / 8, 1 / 8, 1 / 8]];
    kernel = torch.FloatTensor(kernel).unsqueeze(0).unsqueeze(0)
    kernel = kernel.repeat(dim[1],dim[1],1,1);
    weight = nn.Parameter(data=kernel,requires_grad=False);
    if (args.cuda):
        weight = weight.cuda(int(args.device));
    pad = nn.ReflectionPad2d(1);        
    gradMap = F.conv2d(pad(x),weight=weight,stride=1,padding=0);
    #showTensor(gradMap);
    return gradMap;         
    
def sumPatch(x,k):
    dim = x.shape;
    if (args.cuda):
        x = x.cuda(int(args.device));
    kernel = np.ones((2*k+1,2*k+1));
    kernel = kernel/(1.0*(2*k+1)*(2*k+1));
    kernel = torch.FloatTensor(kernel).unsqueeze(0).unsqueeze(0)
    kernel = kernel.repeat(dim[1],dim[1],1,1)    
    weight = nn.Parameter(data=kernel,requires_grad=False);
    if (args.cuda):
        weight = weight.cuda(int(args.device));
    gradMap = F.conv2d(x,weight=weight,stride=1,padding=k);
    #showTensor(gradMap);
    return gradMap;    

def loadPatchesPairPaths2(directory):
    imagePatchesIR = [];
    imagePatchesVIS = [];
    for i in range(0+1,args.trainNumber+1):
        irPatchPath = directory+"/IR/"+str(i)+".png";
        visPatchPath = directory+"/VIS/"+str(i)+".png";
        imagePatchesIR.append(irPatchPath);
        imagePatchesVIS.append(visPatchPath);
    return imagePatchesIR,imagePatchesVIS;
    
def generateTrainNumberIndex(directory=None, expected_count=None):
    """Return image-pair IDs from a pre-split R2T-Fusion training directory.

    The paper split is prepared once with seed 2026 at image-pair level. Reading
    the IDs from ``ir/`` preserves arbitrary IDs produced by that split instead
    of incorrectly assuming that training IDs are the continuous range 1..1600.
    """
    if directory is None:
        return [str(i) for i in range(1, args.trainNumber + 1)]

    ir_dir = os.path.join(directory, "ir")
    vis_dir = os.path.join(directory, "vis")
    text_dir = os.path.join(directory, "text")
    association_dir = os.path.join(directory, "association")
    for required_dir in (ir_dir, vis_dir, text_dir, association_dir):
        if not os.path.isdir(required_dir):
            raise RuntimeError(f"Required training directory does not exist: {required_dir}")

    image_ids = []
    invalid = []
    for filename in os.listdir(ir_dir):
        stem, extension = os.path.splitext(filename)
        if extension.lower() != ".png":
            continue

        required_paths = [os.path.join(vis_dir, stem + ".png")]
        for text_index in range(1, 6):
            required_paths.append(os.path.join(text_dir, f"{stem}_{text_index}.txt"))
            required_paths.append(
                os.path.join(
                    association_dir,
                    f"IVT_LLVIP_2000_imageIndex_{stem}_textIndex_{text_index}",
                    "Final_Finetuned_BinaryInterestedMap.png",
                )
            )

        missing = [path for path in required_paths if not os.path.isfile(path)]
        if missing:
            invalid.append((stem, missing[0]))
        else:
            image_ids.append(stem)

    if invalid:
        examples = "; ".join(
            f"image_id={image_id}, missing={path}" for image_id, path in invalid[:5]
        )
        raise RuntimeError(f"Incomplete image pairs in training split: {examples}")

    image_ids.sort(
        key=lambda value: [
            int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", value)
        ]
    )
    if expected_count is not None and len(image_ids) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} training image pairs, found {len(image_ids)} in "
            f"{directory}. Point --data-root to the pre-split training subset."
        )
    return image_ids

def list_images(directory):
    images = []
    names = []
    dir = listdir(directory)
    dir.sort()
    for file in dir:
        name = file.lower()
        if name.endswith('.png'):
            images.append(join(directory, file))
        elif name.endswith('.jpg'):
            images.append(join(directory, file))
        elif name.endswith('.jpeg'):
            images.append(join(directory, file))
        name1 = name.split('.')
        names.append(name1[0])

    return images


def tensor_load_rgbimage(filename, size=None, scale=None, keep_asp=False):
    img = Image.open(filename).convert('RGB')
    if size is not None:
        if keep_asp:
            size2 = int(size * 1.0 / img.size[0] * img.size[1])
            img = img.resize((size, size2), Image.ANTIALIAS)
        else:
            img = img.resize((size, size), Image.ANTIALIAS)

    elif scale is not None:
        img = img.resize((int(img.size[0] / scale), int(img.size[1] / scale)), Image.ANTIALIAS)
    img = np.array(img).transpose(2, 0, 1)
    img = torch.from_numpy(img).float()
    return img


def tensor_save_rgbimage(tensor, filename, cuda=True):
    if cuda:
        # img = tensor.clone().cpu().clamp(0, 255).numpy()
        img = tensor.cpu().clamp(0, 255).data[0].numpy()
    else:
        # img = tensor.clone().clamp(0, 255).numpy()
        img = tensor.clamp(0, 255).numpy()
    img = img.transpose(1, 2, 0).astype('uint8')
    img = Image.fromarray(img)
    img.save(filename)


def tensor_save_bgrimage(tensor, filename, cuda=False):
    (b, g, r) = torch.chunk(tensor, 3)
    tensor = torch.cat((r, g, b))
    tensor_save_rgbimage(tensor, filename, cuda)


def gram_matrix(y):
    (b, ch, h, w) = y.size()
    features = y.view(b, ch, w * h)
    features_t = features.transpose(1, 2)
    gram = features.bmm(features_t) / (ch * h * w)
    return gram


def matSqrt(x):
    U,D,V = torch.svd(x)
    return U * (D.pow(0.5).diag()) * V.t()

def load_datasetPair(image_path, BATCH_SIZE, num_imgs=None):
    if num_imgs is None:
        num_imgs = len(image_path)
    mod = num_imgs % BATCH_SIZE
    print('BATCH SIZE %d.' % BATCH_SIZE)
    print('Train images number %d.' % num_imgs)
    print('Train images samples %s.' % str(num_imgs / BATCH_SIZE))
    if mod > 0:
        print('Train set has been trimmed %d samples...\n' % mod)
        image_path = image_path[:-mod];    
    num_imgs-=mod
    original_img_path = image_path[:num_imgs]

    # random
    random.shuffle(original_img_path)
    batches = int(len(original_img_path) // BATCH_SIZE)
    return original_img_path, batches

# load training images
def load_dataset(image_path, BATCH_SIZE, num_imgs=None):
    if num_imgs is None:
        num_imgs = len(image_path)
    original_imgs_path = image_path[:num_imgs]
    # random
    random.shuffle(original_imgs_path)
    mod = num_imgs % BATCH_SIZE
    print('BATCH SIZE %d.' % BATCH_SIZE)
    print('Train images number %d.' % num_imgs)
    print('Train images samples %s.' % str(num_imgs / BATCH_SIZE))

    if mod > 0:
        print('Train set has been trimmed %d samples...\n' % mod)
        original_imgs_path = original_imgs_path[:-mod]
    batches = int(len(original_imgs_path) // BATCH_SIZE)
    return original_imgs_path, batches


# def get_image(path, height=256, width=256, mode='L'):
#     if mode == 'L':
#         image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)            
#     elif mode == 'RGB':
#         image = Image.open(path).convert('RGB')
#     image = image/255;
#     return image
# def get_image(path, height=256, width=256, mode='L'):
#     # 检查文件路径是否存在
#     if not os.path.exists(path):
#         print(f"Error: Image {path} not found!")
#         return None
    
#     # 读取图像
#     if mode == 'L':
#         image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
#         if image is None:
#             print(f"Error: Unable to read image in grayscale at {path}")
#             return None
#     elif mode == 'RGB':
#         try:
#             image = Image.open(path).convert('RGB')
#         except Exception as e:
#             print(f"Error: Unable to read image in RGB at {path}: {e}")
#             return None
    
#     # 如果图像读取成功，调整大小
#     image = cv2.resize(image, (width, height)) if image is not None else None

#     # 如果图片为空，返回 None
#     if image is None:
#         print(f"Error: Image {path} is empty or corrupted.")
#         return None

#     # 将图像归一化到[0, 1]区间
#     image = image / 255.0
#     return image
# def get_image(path, height=256, width=256, mode='L'):
#     # 检查文件路径是否存在
#     if not os.path.exists(path):
#         print(f"Error: Image {path} not found!")
#         return None
    
#     # 读取图像
#     if mode == 'L':
#         image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
#         if image is None:
#             print(f"Error: Unable to read image in grayscale at {path}")
#             return None
#     elif mode == 'RGB':
#         try:
#             image = Image.open(path).convert('RGB')
#         except Exception as e:
#             print(f"Error: Unable to read image in RGB at {path}: {e}")
#             return None
    
#     # 只有当 height 和 width 都不为 0 时才调整大小
#     if height != 0 and width != 0:
#         image = cv2.resize(image, (width, height))
#     # 否则保持原尺寸

#     # 如果图片为空，返回 None
#     if image is None:
#         print(f"Error: Image {path} is empty or corrupted.")
#         return None

#     # 将图像归一化到[0, 1]区间
#     image = image / 255.0
#     return image
def get_image(path, height=0, width=0, mode='L'):
    if not os.path.exists(path):
        print(f"Error: Image {path} not found!")
        return None

    if mode == 'L':
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)   # HxW
        if img is None:
            print(f"Error: Unable to read image in grayscale at {path}")
            return None
    elif mode == 'RGB':
        img = cv2.imread(path, cv2.IMREAD_COLOR)       # BGR, HxWx3
        if img is None:
            print(f"Error: Unable to read image in RGB at {path}")
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)     # -> RGB
    else:
        raise ValueError(f"Unknown mode={mode}")

    if height != 0 and width != 0:
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)

    img = img.astype(np.float32) / 255.0
    return img

def get_train_images_auto2(paths, height=256, width=256, mode='RGB'):
    if isinstance(paths, str):
        paths = [paths]
    images = []
    for path in paths:
        image = get_image(path, height, width, mode=mode)
        if mode == 'L':
            image = np.reshape(image, [1, image.shape[0], image.shape[1]])
        else:
            image = np.reshape(image, [image.shape[2], image.shape[0], image.shape[1]])
        images.append(image)

    images = np.stack(images, axis=0)
    images = torch.from_numpy(images).float()
    return images

def get_train_images_auto(pre, paths, height=256, width=256, mode='RGB'):
    if isinstance(paths, str):
        paths = [paths]
    images = []
    for path in paths:
        image = get_image(pre+"/"+path+".png", height, width, mode=mode)
        if mode == 'L':
            image = np.reshape(image, [1, image.shape[0], image.shape[1]])
        else:
            image = np.reshape(image, [image.shape[2], image.shape[0], image.shape[1]])
        images.append(image)

    images = np.stack(images, axis=0)
    images = torch.from_numpy(images).float();
    return images
    
# def get_single_train_image(path):
#     images = []
#     mode = 'L';
#     image = get_image(path, 0, 0, mode='L')
#     if image is None:
#         raise IOError(f"Failed to read image: {path}")
#     if mode == 'L':
#         image = np.reshape(image, [1, image.shape[0], image.shape[1]]);
        
#     images.append(image)
#     images = np.stack(images, axis=0)
#     images = torch.from_numpy(images).float();
#     return images
def get_single_train_image_rgb(path):
    """
    读取 RGB 图像并返回 torch tensor: [1, 3, H, W]
    保持与 get_single_train_image 一致：只读 1 张图，float32
    """
    images = []
    image = get_image(path, 0, 0, mode='RGB')
    if image is None:
        raise IOError(f"Failed to read image: {path}")

    # image: H x W x 3  ->  3 x H x W
    if image.ndim != 3 or image.shape[2] != 3:
        raise IOError(f"Expected RGB image with 3 channels, got shape={getattr(image, 'shape', None)}: {path}")

    image = np.transpose(image, (2, 0, 1))  # [3,H,W]
    images.append(image)

    images = np.stack(images, axis=0)       # [1,3,H,W]
    images = torch.from_numpy(images).float()
    return images


def get_single_train_image(path, mode='L'):
    image = get_image(path, 0, 0, mode=mode)
    if image is None:
        raise IOError(f"Failed to read image: {path}")

    if mode == 'L':
        # image: HxW -> 1xHxW
        image = np.reshape(image, [1, image.shape[0], image.shape[1]])
    elif mode == 'RGB':
        # image: HxWx3 -> 3xHxW
        image = np.transpose(image, (2, 0, 1))
    else:
        raise ValueError(f"Unknown mode={mode}")

    # -> 1xCxHxW
    image = np.expand_dims(image, axis=0)
    return torch.from_numpy(image).float()


def get_test_images(paths, height=None, width=None, mode='RGB'):
    ImageToTensor = transforms.Compose([transforms.ToTensor()])
    if isinstance(paths, str):
        paths = [paths]
    images = []
    for path in paths:
        image = get_image(path, height, width, mode=mode)
        if mode == 'L':
            image = np.reshape(image, [1, image.shape[0], image.shape[1]])
        else:
            # test = ImageToTensor(image).numpy()
            # shape = ImageToTensor(image).size()
            image = ImageToTensor(image).float().numpy()*255
    images.append(image)
    images = np.stack(images, axis=0)
    images = torch.from_numpy(images).float()
    return images


# colormap
def colormap():
    return mpl.colors.LinearSegmentedColormap.from_list('cmap', ['#FFFFFF', '#98F5FF', '#00FF00', '#FFFF00','#FF0000', '#8B0000'], 256)

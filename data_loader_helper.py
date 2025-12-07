import tensorflow as tf
from dataclasses import dataclass
from typing import Optional, List
AUTOTUNE = tf.data.AUTOTUNE

# PATCH_SIZE = 128
PATCH_SIZE = 64

@dataclass
class SceneComponent:
    noisy: str
    clean: str
    albedo: str
    normal: str

    # functionality of the following isn't clear - try later
    depth: str
    direct: str

def read_img(path):
    img_in_bytes = tf.io.read_file(path)

    # make sure in RGB format
    img = tf.image.decode_image(img_in_bytes, channels=3)

    # in dtype float32 
    img = tf.image.convert_image_dtype(image=img, dtype=tf.float32)
    return img

def load_stack_img(noisy_path, clean_path, albedo_path, normal_path, depth_path, direct_path):
    noisy_imgs = read_img(noisy_path)
    clean_imgs = read_img(clean_path)
    albedo_imgs = read_img(albedo_path)
    normal_imgs = read_img(normal_path)
    depth_imgs = read_img(depth_path)
    direct_imgs = read_img(direct_path)

    inputs = tf.concat([noisy_imgs, albedo_imgs, normal_imgs, depth_imgs, direct_imgs], axis=-1)
    target = tf.concat([clean_imgs], axis=-1)

    return inputs, target

# crop to smaller sub-images due to dataset limitations
def crop(inputs, target):
    height = tf.shape(inputs)[0]
    width = tf.shape(inputs)[1]
    channel_in = tf.shape(inputs)[2] # there should be 15 channels
    stacked = tf.concat([inputs, target], axis=-1) # height, widht, channel
    crop_area = tf.stack([PATCH_SIZE, PATCH_SIZE, channel_in + 3], axis=-1) # need extra 3 for clean!!
    cropped = tf.image.random_crop(stacked, size=crop_area)

    inputs_cropped = cropped[..., :channel_in]
    target_cropped = cropped[..., channel_in:]
    return inputs_cropped, target_cropped


def build_training_dataset(scenes: list[SceneComponent], batch_size=8, repeat=True, shuffle=True):
    noisy_imgs = [scene.noisy for scene in scenes]
    clean_imgs = [scene.clean for scene in scenes]
    albedo_imgs = [scene.albedo for scene in scenes]
    normal_imgs = [scene.normal for scene in scenes]
    depth_imgs = [scene.depth for scene in scenes]
    direct_imgs = [scene.direct for scene in scenes]

    # to tf.tensor for further processing
    noisy_imgs_path_tensor = tf.constant(noisy_imgs)
    clean_imgs_path_tensor = tf.constant(clean_imgs)
    albedo_imgs_path_tensor = tf.constant(albedo_imgs)
    normal_imgs_path_tensor = tf.constant(normal_imgs)
    depth_imgs_path_tensor = tf.constant(depth_imgs)
    direct_imgs_path_tensor = tf.constant(direct_imgs)

    dataset = tf.data.Dataset.from_tensor_slices((noisy_imgs_path_tensor,
                                                  clean_imgs_path_tensor,
                                                  albedo_imgs_path_tensor,
                                                  normal_imgs_path_tensor,
                                                  depth_imgs_path_tensor,
                                                  direct_imgs_path_tensor))
    
    dataset = dataset.map(load_stack_img, num_parallel_calls=AUTOTUNE)
    dataset = dataset.cache() # optimize for GPU
    dataset = dataset.repeat()
    dataset = dataset.shuffle(buffer_size=len(scenes) * 6) # enhance shuffling
    dataset = dataset.map(crop, num_parallel_calls=AUTOTUNE)
    dataset = dataset.batch(batch_size)

    return dataset



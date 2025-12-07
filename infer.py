import tensorflow as tf

def read_img(path):
    img_in_bytes = tf.io.read_file(path)

    # make sure in RGB format
    img = tf.image.decode_image(img_in_bytes, channels=3)

    # in dtype float32 
    img = tf.image.convert_image_dtype(image=img, dtype=tf.float32)
    return img

model = tf.keras.models.load_model("model", compile=False)
model.summary()

noisy  = read_img("test/noisy.png")
albedo = read_img("test/albedo.png")
normal = read_img("test/normal.png")
depth  = read_img("test/depth.png")
direct = read_img("test/direct.png")

# prevent size mismatch. normally not required
albedo = tf.image.resize(albedo, noisy.shape[:2])
normal = tf.image.resize(normal, noisy.shape[:2])
depth  = tf.image.resize(depth, noisy.shape[:2])
direct = tf.image.resize(direct, noisy.shape[:2])

input = tf.concat([noisy, albedo, normal, depth, direct], axis=-1)
input = tf.expand_dims(input, 0)

denoised_img = model.predict(input)[0]
denoised_img = tf.clip_by_value(denoised_img, 0.0, 1.0)

out_uint8 = tf.image.convert_image_dtype(denoised_img, dtype=tf.uint8)
tf.keras.utils.save_img("test/denoised_output.png", out_uint8)
print("saved")
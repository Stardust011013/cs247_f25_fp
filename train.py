from data_loader_helper import build_training_dataset, SceneComponent
import tensorflow as tf
from keras import layers, Model
from denoiser_model import build_unet

SCENES = [
    # --------------------------------------------------
    # cornell_box
    # --------------------------------------------------
    SceneComponent(
        noisy  = "dataset/cornell_box/CornellBox_noisy.png",
        clean  = "dataset/cornell_box/CornellBox_clean.png",
        albedo = "dataset/cornell_box/CornellBox_albedo.png",
        normal = "dataset/cornell_box/CornellBox_normal.png",
        depth  = "dataset/cornell_box/CornellBox_depth.png",
        direct = "dataset/cornell_box/CornellBox_direct.png",
    ),

    # --------------------------------------------------
    # cornell_box_glossy
    # --------------------------------------------------
    SceneComponent(
        noisy  = "dataset/cornell_box_glossy/CornellBox-glossy_noisy.png",
        clean  = "dataset/cornell_box_glossy/CornellBox-glossy_clean.png",
        albedo = "dataset/cornell_box_glossy/CornellBox-glossy_albedo.png",
        normal = "dataset/cornell_box_glossy/CornellBox-glossy_normal.png",
        depth  = "dataset/cornell_box_glossy/CornellBox-glossy_depth.png",
        direct = "dataset/cornell_box_glossy/CornellBox-glossy_direct.png",
    ),

    # # --------------------------------------------------
    # # cornell_box_glossy_floor
    # # --------------------------------------------------
    # SceneComponent(
    #     noisy  = "dataset/cornell_box_glossy_floor/CornellBox_glossy_floor_noisy.png",
    #     clean  = "dataset/cornell_box_glossy_floor/CornellBox_glossy_floor_clean.png",
    #     albedo = "dataset/cornell_box_glossy_floor/CornellBox_glossy_floor_albedo.png",
    #     normal = "dataset/cornell_box_glossy_floor/CornellBox_glossy_floor_normal.png",
    #     depth  = "dataset/cornell_box_glossy_floor/CornellBox_glossy_floor_depth.png",
    #     direct = "dataset/cornell_box_glossy_floor/CornellBox_glossy_floor_direct.png",
    # ),

    # --------------------------------------------------
    # cornell_box_mirror
    # --------------------------------------------------
    SceneComponent(
        noisy  = "dataset/cornell_box_mirror/CornellBox-Mirror_noisy.png",
        clean  = "dataset/cornell_box_mirror/CornellBox-Mirror_clean.png",
        albedo = "dataset/cornell_box_mirror/CornellBox-Mirror_albedo.png",
        normal = "dataset/cornell_box_mirror/CornellBox-Mirror_normal.png",
        depth  = "dataset/cornell_box_mirror/CornellBox-Mirror_depth.png",
        direct = "dataset/cornell_box_mirror/CornellBox-Mirror_direct.png",
    ),

    # --------------------------------------------------
    # cornell_box_sphere
    # --------------------------------------------------
    SceneComponent(
        noisy  = "dataset/cornell_box_sphere/CornellBox-Sphere_noisy.png",
        clean  = "dataset/cornell_box_sphere/CornellBox-Sphere_clean.png",
        albedo = "dataset/cornell_box_sphere/CornellBox-Sphere_albedo.png",
        normal = "dataset/cornell_box_sphere/CornellBox-Sphere_normal.png",
        depth  = "dataset/cornell_box_sphere/CornellBox-Sphere_depth.png",
        direct = "dataset/cornell_box_sphere/CornellBox-Sphere_direct.png",
    ),
]

training_dataset = build_training_dataset(SCENES, batch_size=128, repeat=True, shuffle=True)

model = build_unet(base_filters=96)
model.summary()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="mae",
    metrics=["mae"],
)

model.fit(
    training_dataset,
    epochs=20,
    steps_per_epoch=500,
    # use_multiprocessing=True,
)

model.save("model")
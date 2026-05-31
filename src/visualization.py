import cv2
import matplotlib.pyplot as plt

def show_original_image(img_rgb):

    plt.figure(figsize=(12,7))

    plt.imshow(img_rgb)

    plt.title("Imagen Original")

    plt.axis("off")

def show_histograms_and_grayscale(
    gray_sup,
    gray_inf,
    blur_sup,
    blur_inf
):

    fig, axs = plt.subplots(
        2,
        2,
        figsize=(14,10)
    )

    # ROI Superior en gris
    axs[0,0].imshow(
        gray_sup,
        cmap="gray"
    )
    axs[0,0].set_title(
        "ROI Superior - Escala de Grises"
    )
    axs[0,0].axis("off")

    # Histograma superior
    axs[1,0].hist(
        blur_sup.ravel(),
        bins=256,
        range=[0,256]
    )

    axs[1,0].axvline(
        x=81,
        color="r",
        linestyle="--",
        label="Umbral = 81"
    )

    axs[1,0].set_title(
        "Histograma ROI Superior"
    )

    axs[1,0].legend()

    # ROI Inferior en gris
    axs[0,1].imshow(
        gray_inf,
        cmap="gray"
    )
    axs[0,1].set_title(
        "ROI Inferior - Escala de Grises"
    )
    axs[0,1].axis("off")

    # Histograma inferior
    axs[1,1].hist(
        blur_inf.ravel(),
        bins=256,
        range=[0,256]
    )

    axs[1,1].axvline(
        x=95,
        color="r",
        linestyle="--",
        label="Umbral = 95"
    )

    axs[1,1].set_title(
        "Histograma ROI Inferior"
    )

    axs[1,1].legend()

    plt.tight_layout()

import cv2

def show_segmentation_results(
    gray_sup,
    gray_inf,
    mask_sup,
    mask_inf,
    roi_sup,
    roi_inf,
    contornos_sup,
    contornos_inf
):

    roi_sup_draw = roi_sup.copy()
    roi_inf_draw = roi_inf.copy()

    cv2.drawContours(
        roi_sup_draw,
        contornos_sup,
        -1,
        (255,0,0),
        3
    )

    cv2.drawContours(
        roi_inf_draw,
        contornos_inf,
        -1,
        (255,0,0),
        3
    )

    fig, axs = plt.subplots(
        3,
        2,
        figsize=(18,10)
    )

    # SUPERIOR

    axs[0,0].imshow(
        gray_sup,
        cmap="gray"
    )
    axs[0,0].set_title(
        "Superior - Escala de Grises"
    )
    axs[0,0].axis("off")

    axs[1,0].imshow(
        mask_sup,
        cmap="gray"
    )
    axs[1,0].set_title(
        "Superior - Máscara"
    )
    axs[1,0].axis("off")

    axs[2,0].imshow(
        roi_sup_draw
    )
    axs[2,0].set_title(
        f"Superior - {len(contornos_sup)} Paneles"
    )
    axs[2,0].axis("off")

    # INFERIOR

    axs[0,1].imshow(
        gray_inf,
        cmap="gray"
    )
    axs[0,1].set_title(
        "Inferior - Escala de Grises"
    )
    axs[0,1].axis("off")

    axs[1,1].imshow(
        mask_inf,
        cmap="gray"
    )
    axs[1,1].set_title(
        "Inferior - Máscara"
    )
    axs[1,1].axis("off")

    axs[2,1].imshow(
        roi_inf_draw
    )
    axs[2,1].set_title(
        f"Inferior - {len(contornos_inf)} Paneles"
    )
    axs[2,1].axis("off")

    plt.tight_layout()
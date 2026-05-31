from src.image_loader import load_image
from src.preprocessing import *
from src.segmentation import *
from src.morphology import *
from src.counting import *

from src.evaluation import print_evaluation
from src.visualization import *

# =========================================================
# 1. CARGA DE IMAGEN
# =========================================================

img_rgb = load_image(
    "images/DJI_0613.JPG"
)

# =========================================================
# 2. PREPROCESAMIENTO
# =========================================================

roi_sup, roi_inf = extract_rois(
    img_rgb
)

gray_sup, blur_sup = grayscale_and_blur(
    roi_sup
)

gray_inf, blur_inf = grayscale_and_blur(
    roi_inf
)

# =========================================================
# 3. SEGMENTACIÓN
# =========================================================

mask_sup = segment_upper(
    blur_sup
)

mask_inf = segment_lower(
    blur_inf
)

# =========================================================
# 4. POSTPROCESAMIENTO MORFOLÓGICO
# =========================================================

mask_sup = clean_mask(mask_sup)
mask_inf = clean_mask(mask_inf)

# =========================================================
# 5. CONTEO DE PANELES
# =========================================================

paneles_sup = count_panels(mask_sup)
paneles_inf = count_panels(mask_inf)

conteo_sup = len(paneles_sup)
conteo_inf = len(paneles_inf)

# =========================================================
# 6. VALIDACIÓN
# =========================================================

conteo_real_sup = 36
conteo_real_inf = 36

print_evaluation(
    conteo_real_sup,
    conteo_sup,
    conteo_real_inf,
    conteo_inf
)

# =========================================================
# 7. VISUALIZACIÓN
# =========================================================

show_original_image(
    img_rgb
)

show_histograms_and_grayscale(
    gray_sup,
    gray_inf,
    blur_sup,
    blur_inf
)

show_segmentation_results(
    gray_sup,
    gray_inf,
    mask_sup,
    mask_inf,
    roi_sup,
    roi_inf,
    paneles_sup,
    paneles_inf
)

plt.show()

# =========================================================
# 8. MOSTRAR TODAS LAS FIGURAS
# =========================================================

plt.show()
"""OpenCV-based server for the Image Watermark App.
This module processes uploaded images and applies a logo and text watermark using OpenCV.
"""

from flask import Flask, render_template, request, url_for  # web framework
import os  # filesystem utilities
import uuid  # unique id generation for filenames
from datetime import datetime  # timestamping filenames
from werkzeug.utils import secure_filename  # safe filename handling
import cv2  # OpenCV for image processing
import numpy as np  # numeric arrays used with OpenCV

app = Flask(__name__)  # create Flask app instance

# output folder for saved images (absolute path inside app static)
OUTPUT_FOLDER = os.path.join(app.root_path, "static", "output")
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER

if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)  # ensure output dir exists

# allowed file extensions for uploads
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}


def allowed_file(filename):
    """Return True if filename has an allowed extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def read_image_cv(file_storage):
    """Read a Flask `FileStorage` into an OpenCV BGRA image.

    Steps:
    - read raw bytes from the uploaded file
    - decode with OpenCV to preserve channels (including alpha if present)
    - ensure the result has 4 channels (BGRA) for consistent overlay handling
    """
    data = file_storage.read()  # read raw bytes from upload
    nparr = np.frombuffer(data, np.uint8)  # create 1D numpy array from bytes
    img = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)  # decode image (preserve alpha)
    if img is None:
        raise ValueError("Could not decode image")  # decoding failed
    # ensure 4 channels (BGRA) for consistent processing
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)  # grayscale -> BGRA
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)  # BGR -> BGRA
    return img


def resize_keep_aspect_cv(img: np.ndarray, max_width=4000, max_height=4000):
    """Resize `img` to fit within (max_width, max_height) keeping aspect ratio."""
    h, w = img.shape[:2]  # height, width
    if w <= max_width and h <= max_height:
        return img  # no resize needed
    ratio = min(max_width / w, max_height / h)  # scale factor
    new_w = int(w * ratio)  # new width
    new_h = int(h * ratio)  # new height
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)  # high-quality resize


def overlay_image_alpha(base: np.ndarray, overlay: np.ndarray, x: int, y: int):
    """Overlay `overlay` (BGRA) onto `base` (BGRA) at position (x, y).

    Only the RGB channels of `base` are modified; alpha of `base` is preserved.
    This handles partial overlaps when the overlay is partially out of bounds.
    """
    bh, bw = base.shape[:2]  # base height and width
    oh, ow = overlay.shape[:2]  # overlay height and width
    if x >= bw or y >= bh:
        return base  # overlay is fully outside
    # compute overlap width/height
    w = min(ow, bw - x)
    h = min(oh, bh - y)
    if w <= 0 or h <= 0:
        return base  # no overlap region

    roi = base[y:y+h, x:x+w].astype(float)  # region of interest from base
    ol = overlay[0:h, 0:w].astype(float)  # corresponding part of overlay

    alpha = ol[:, :, 3] / 255.0  # normalized alpha mask
    alpha = alpha[:, :, np.newaxis]  # shape (h, w, 1) for broadcasting

    out = ol[:, :, :3] * alpha + roi[:, :, :3] * (1 - alpha)  # alpha blend RGB
    base[y:y+h, x:x+w, :3] = np.clip(out, 0, 255).astype(np.uint8)  # write blended RGB back
    return base


@app.route("/", methods=["GET", "POST"])
def index():
    """Main route: renders form on GET, processes uploads on POST."""
    output_image = None  # path to generated image for template
    message = None  # feedback message for template

    if request.method == "POST":
        image_file = request.files.get("image")  # main image upload
        logo_file = request.files.get("logo")  # optional logo upload
        text = request.form.get("text", "")  # optional watermark text

        if not image_file or image_file.filename == "":
            message = "Please upload a main image."
            return render_template("index.html", output_image=None, message=message)

        if not allowed_file(image_file.filename):
            message = "Main image must be PNG/JPG/JPEG."
            return render_template("index.html", output_image=None, message=message)

        try:
            # Read main image via OpenCV and resize to reasonable maximums
            image_file.stream.seek(0)  # ensure stream at start
            base = read_image_cv(image_file)  # decode upload into BGRA image
            base = resize_keep_aspect_cv(base, max_width=3000, max_height=3000)  # limit size
            base_h, base_w = base.shape[:2]  # base image dimensions

            # If logo provided, overlay it (centered)
            if logo_file and logo_file.filename != "" and allowed_file(logo_file.filename):
                logo_file.stream.seek(0)  # reset logo stream
                logo = read_image_cv(logo_file)  # decode logo into BGRA
                # scale logo to 25% of base width/height
                logo_max_w = int(base_w * 0.25)
                logo_max_h = int(base_h * 0.25)
                logo = resize_keep_aspect_cv(logo, max_width=logo_max_w, max_height=logo_max_h)

                lw, lh = logo.shape[1], logo.shape[0]  # logo width/height
                pos_x = (base_w - lw) // 2  # center x
                pos_y = (base_h - lh) // 2  # center y

                try:
                    logo_opacity_pct = float(request.form.get("logo_opacity", "80"))  # percent
                except Exception:
                    logo_opacity_pct = 80.0
                logo_opacity = max(0.0, min(100.0, logo_opacity_pct)) / 100.0  # normalized 0..1

                if logo_opacity < 1.0:
                    # scale overlay alpha channel by desired opacity
                    logo = logo.copy()
                    logo_alpha = logo[:, :, 3].astype(float) * logo_opacity
                    logo[:, :, 3] = np.clip(logo_alpha, 0, 255).astype(np.uint8)

                base = overlay_image_alpha(base, logo, pos_x, pos_y)  # composite logo

            # Add text watermark (bottom-right) if provided
            if text:
                try:
                    text_opacity_pct = float(request.form.get("text_opacity", "100"))
                except Exception:
                    text_opacity_pct = 100.0
                text_opacity = max(0.0, min(100.0, text_opacity_pct)) / 100.0  # 0..1

                # compute font parameters based on image width
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_size = max(16, base_w // 30)  # rough pixel-based font target
                font_scale = max(0.5, font_size / 40.0)  # OpenCV font scale
                thickness = max(1, font_size // 20)  # stroke thickness

                (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)  # text size
                padding = int(base_w * 0.02)  # padding from edges
                x = base_w - text_w - padding  # bottom-right x
                y = base_h - padding  # bottom-right baseline y

                # draw text onto an RGBA overlay (stroke then fill) to allow opacity blending
                overlay = np.zeros_like(base)  # empty overlay same size as base
                cv2.putText(overlay, text, (x, y), font, font_scale, (0, 0, 0), thickness + 1, lineType=cv2.LINE_AA)  # stroke
                cv2.putText(overlay, text, (x, y), font, font_scale, (255, 255, 255), thickness, lineType=cv2.LINE_AA)  # fill

                # compute alpha mask from overlay and incorporate requested opacity
                gray = cv2.cvtColor(overlay[:, :, :3], cv2.COLOR_BGR2GRAY)  # gray mask of drawn text
                mask = (gray > 0).astype(float) * (text_opacity)  # boolean mask scaled by opacity
                alpha_channel = (mask * 255).astype(np.uint8)  # 0..255 alpha
                overlay[:, :, 3] = alpha_channel  # set overlay alpha

                base = overlay_image_alpha(base, overlay, 0, 0)  # composite text overlay

            # Convert BGRA to BGR for saving as JPEG
            final_bgr = cv2.cvtColor(base, cv2.COLOR_BGRA2BGR)

            # create a unique filename and save result
            filename = secure_filename(f"watermarked_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}.jpg")
            output_path = os.path.join(app.config["OUTPUT_FOLDER"], filename)
            cv2.imwrite(output_path, final_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])  # high quality JPEG

            output_image = f"output/{filename}"  # relative path for template
            message = "Watermark applied successfully."  # success message

        except Exception as e:
            message = f"Error processing image: {e}"  # capture exceptions for template

    return render_template("index.html", output_image=output_image, message=message)


if __name__ == "__main__":
    app.run(debug=True)  # start dev server when run directly
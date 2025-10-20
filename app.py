import os
import io
import random
import re
from flask import Flask, request, send_file
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps
from transformers import BlipProcessor, BlipForConditionalGeneration, pipeline
import torch
import math
from flask_cors import CORS

app = Flask(__name__)
CORS(app) # Enable Cross-Origin Resource Sharing

# ---------- Load Models ----------
print("Loading AI models (this may take a while)...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Model for describing the image
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
print("BLIP loaded.")

# Model for choosing captions (100% free and local)
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=device)
print("Zero-Shot model loaded.")


# ---------- AI Helper Functions ----------
def get_short_concept_free(theme_text):
    """
    Uses a local Zero-Shot model to find the best emotional word for the image description.
    """
    candidate_labels = [
        "Serenity", "Love", "Adventure", "Joy", "Mystery", "Nostalgia", "Chaos",
        "Wonder", "Peace", "Energy", "Solitude", "Bliss", "Melancholy", "Dreamy", 
        "Vibrant", "Hope", "Togetherness", "Freedom"
    ]
    try:
        result = classifier(theme_text, candidate_labels)
        return result['labels'][0]
    except Exception as e:
        print(f"Hugging Face classifier error: {e}")
        return None

def fallback_concept(theme_text):
    """Simple heuristic fallback to pick descriptive words from BLIP caption."""
    stopwords = {
        "the", "a", "an", "and", "with", "in", "on", "near", "at", "of", "for", "to", "is",
        "are", "people", "person", "man", "woman", "men", "women", "there", "this", "that",
        "it", "sits", "stands"
    }
    cleaned = re.sub(r"[^\w\s]", "", theme_text).lower()
    words = [w for w in cleaned.split() if len(w) > 3 and w not in stopwords]
    if not words:
        words = [w for w in re.sub(r"[^\w\s]", "", theme_text).lower().split() if len(w) > 2]
    if not words: return "A Moment"
    return " ".join(p.title() for p in words[:2])

def get_short_concept(theme_text):
    """Return a concept, preferring the free HF model then fallback."""
    concept = get_short_concept_free(theme_text)
    if concept:
        return concept
    return fallback_concept(theme_text)


# ---------- Color Helpers ----------
def get_least_visible_color(img):
    hist = img.convert("RGB").histogram()
    r, g, b = hist[0:256], hist[256:512], hist[512:768]
    return (r.index(min(r)), g.index(min(g)), b.index(min(b)))

def get_most_visible_color(img):
    hist = img.convert("RGB").histogram()
    r, g, b = hist[0:256], hist[256:512], hist[512:768]
    return (r.index(max(r)), g.index(max(g)), b.index(max(b)))

def adjust_color(color, factor=1.4):
    r, g, b = color
    return (min(int(r * factor), 255), min(int(g * factor), 255), min(int(b * factor), 255))

def darken_color(color, factor=0.7):
    r, g, b = color
    return (int(r * factor), int(g * factor), int(b * factor))

def lighten_color(color, factor=1.3):
    r, g, b = color
    return (min(int(r * factor), 255), min(int(g * factor), 255), min(int(b * factor), 255))


# ---------- Frame Generators ----------
def soft_gradient_frame(img, border_size, color_outer, color_inner):
    w, h = img.width + 2 * border_size, img.height + 2 * border_size
    base = Image.new("RGBA", (w, h), color_outer + (255,))
    draw = ImageDraw.Draw(base)
    for i in range(border_size):
        ratio = i / max(border_size - 1, 1)
        r = int(color_outer[0] * (1 - ratio) + color_inner[0] * ratio)
        g = int(color_outer[1] * (1 - ratio) + color_inner[1] * ratio)
        b = int(color_outer[2] * (1 - ratio) + color_inner[2] * ratio)
        draw.rectangle([i, i, w - i - 1, h - i - 1], outline=(r, g, b, 200))
    base.paste(img.convert("RGBA"), (border_size, border_size), img.convert("RGBA"))
    return base.filter(ImageFilter.GaussianBlur(radius=0.3))

def pattern_frame(img, border_size, base_color):
    w, h = img.width + 2 * border_size, img.height + 2 * border_size
    frame = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(frame)
    spacing = int(border_size * 0.4)
    for x in range(0, w, spacing):
        for y in range(0, h, spacing):
            if not (x < border_size or x > w - border_size or y < border_size or y > h - border_size):
                continue
            shape = random.choice(["dot", "square"])
            fill = adjust_color(base_color, random.uniform(0.8, 1.2)) + (random.randint(100, 200),)
            if shape == "dot":
                r = spacing // 4
                draw.ellipse([x - r, y - r, x + r, y + r], fill=fill)
            else:
                s = spacing // 3
                draw.rectangle([x - s, y - s, x + s, y + s], fill=fill)
    frame.paste(img.convert("RGBA"), (border_size, border_size), img.convert("RGBA"))
    return frame

def wave_frame(img, border_size, base_color):
    w, h = img.width + 2 * border_size, img.height + 2 * border_size
    frame = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(frame)
    amp, wave_len, thick = border_size * 0.3, border_size * 1.2, max(3, border_size // 12)
    for x in range(0, w, 4):
        y_top = int(border_size + amp * math.sin(2 * math.pi * x / wave_len))
        y_bot = int(h - border_size + amp * math.sin(2 * math.pi * x / wave_len))
        draw.line([(x, y_top), (x, y_top + thick)], fill=base_color + (180,), width=thick)
        draw.line([(x, y_bot), (x, y_bot + thick)], fill=base_color + (180,), width=thick)
    for y in range(0, h, 4):
        x_left = int(border_size + amp * math.sin(2 * math.pi * y / wave_len))
        x_right = int(w - border_size + amp * math.sin(2 * math.pi * y / wave_len))
        draw.line([(x_left, y), (x_left + thick, y)], fill=base_color + (180,), width=thick)
        draw.line([(x_right, y), (x_right + thick, y)], fill=base_color + (180,), width=thick)
    frame.paste(img.convert("RGBA"), (border_size, border_size), img.convert("RGBA"))
    return frame

def geometric_frame(img, border_size, base_color):
    w, h = img.width + 2 * border_size, img.height + 2 * border_size
    frame = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(frame)
    for _ in range(border_size * 4):
        x, y = random.randint(0, w), random.randint(0, h)
        if not (x < border_size * 1.2 or x > w - border_size * 1.2 or y < border_size * 1.2 or y > h - border_size * 1.2):
            continue
        size = random.randint(int(border_size * 0.3), int(border_size * 1.2))
        fill = adjust_color(base_color, random.uniform(0.7, 1.3)) + (random.randint(60, 150),)
        shape = random.choice(["triangle", "circle", "polygon"])
        if shape == "triangle":
            pts = [(x, y), (x + size, y + random.randint(-size, size)), (x - size, y + random.randint(-size, size))]
            draw.polygon(pts, fill=fill)
        elif shape == "circle":
            draw.ellipse([x - size, y - size, x + size, y + size], fill=fill)
        else:
            pts = [(x + random.randint(-size, size), y + random.randint(-size, size)) for _ in range(5)]
            draw.polygon(pts, fill=fill)
    frame.paste(img.convert("RGBA"), (border_size, border_size), img.convert("RGBA"))
    return frame

def paint_splash_frame(img, border_size, base_color):
    w, h = img.width + 2 * border_size, img.height + 2 * border_size
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for _ in range(int(border_size * 6)):
        x, y = random.randint(0, w), random.randint(0, h)
        if not (x < border_size or x > w - border_size or y < border_size or y > h - border_size): continue
        radius = random.randint(int(border_size * 0.15), int(border_size * 0.9))
        fill = adjust_color(base_color, random.uniform(0.8, 1.2)) + (random.randint(80, 180),)
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=fill)
    canvas.paste(img.convert("RGBA"), (border_size, border_size), img.convert("RGBA"))
    return canvas.filter(ImageFilter.GaussianBlur(radius=0.6))

def torn_paper_frame(img, border_size, base_color):
    w, h = img.width + 2 * border_size, img.height + 2 * border_size
    paper_color, shadow_color = lighten_color(base_color, factor=5), darken_color(base_color, factor=0.5) + (80,)
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    def generate_jagged_path(x_start, y_start, x_end, y_end, segments, jag):
        path = [(x_start, y_start)]
        dx, dy = (x_end - x_start) / segments, (y_end - y_start) / segments
        for i in range(1, segments):
            px, py = x_start + i * dx, y_start + i * dy
            if dx == 0: px += random.uniform(-jag, jag)
            else: py += random.uniform(-jag, jag)
            path.append((px, py))
        path.append((x_end, y_end)); return path
    jag = border_size * 0.2
    path = (generate_jagged_path(0, 0, w, 0, 100, jag) + 
            generate_jagged_path(w, 0, w, h, 100, jag)[1:] + 
            generate_jagged_path(w, h, 0, h, 100, jag)[1:] + 
            generate_jagged_path(0, h, 0, 0, 100, jag)[1:])
    shadow_offset = int(border_size * 0.1)
    draw.polygon([(p[0] + shadow_offset, p[1] + shadow_offset) for p in path], fill=shadow_color)
    draw.polygon(path, fill=paper_color)
    canvas.paste(img.convert("RGBA"), (border_size, border_size), img.convert("RGBA")); return canvas

def sketchy_lines_frame(img, border_size, base_color):
    w, h = img.width + 2 * border_size, img.height + 2 * border_size
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    jitter = border_size * 0.15
    for i in range(5):
        color = darken_color(base_color, random.uniform(0.6, 1.0)) + (random.randint(100, 200),)
        tl = (border_size+random.uniform(-jitter, jitter), border_size+random.uniform(-jitter, jitter))
        tr = (w-border_size+random.uniform(-jitter, jitter), border_size+random.uniform(-jitter, jitter))
        br = (w-border_size+random.uniform(-jitter, jitter), h-border_size+random.uniform(-jitter, jitter))
        bl = (border_size+random.uniform(-jitter, jitter), h-border_size+random.uniform(-jitter, jitter))
        draw.line([tl, tr, br, bl, tl], fill=color, width=random.randint(1, 3))
    canvas.paste(img.convert("RGBA"), (border_size, border_size), img.convert("RGBA")); return canvas

def filmstrip_frame(img, border_size, base_color):
    bar_h = int(border_size * 0.8)
    new_h = int(img.width * 2 / 3); img_r = img.resize((img.width, new_h), Image.Resampling.LANCZOS)
    w, h = img_r.width, new_h + (2 * bar_h)
    canvas = Image.new("RGBA", (w, h), (15, 15, 15, 255))
    draw = ImageDraw.Draw(canvas)
    sprocket_h, sprocket_w = int(bar_h * 0.4), int(bar_h * 0.6)
    spacing = int(sprocket_w * 1.8)
    y_top = (bar_h - sprocket_h) // 2; y_bottom = h - bar_h + y_top
    for x in range(spacing, w - spacing, spacing):
        draw.rectangle([x, y_top, x + sprocket_w, y_top + sprocket_h], fill=(25, 25, 25))
        draw.rectangle([x, y_bottom, x + sprocket_w, y_bottom + sprocket_h], fill=(25, 25, 25))
    canvas.paste(img_r.convert("RGBA"), (0, bar_h)); return canvas

def digital_rain_frame(img, border_size, base_color, accent_color):
    w, h = img.width + 2 * border_size, img.height + 2 * border_size
    bg_color = darken_color(base_color, 0.1)
    canvas = Image.new("RGBA", (w, h), bg_color + (255,))
    draw = ImageDraw.Draw(canvas)
    charset = "0123456789ABCDEF"
    try: font = ImageFont.truetype("cour.ttf", 14)
    except IOError: font = ImageFont.truetype("DejaVuSans-Bold.ttf", 12)
    col_width, font_size = int(draw.textlength("M", font=font)), font.size
    for x in range(0, w, col_width):
        stream_len, start_y = random.randint(10, 40), random.randint(-40 * font_size, h)
        brightest = lighten_color(accent_color, 2.5)
        for i in range(stream_len):
            y = start_y + (i * font_size)
            if not (0 <= y < h): continue
            ratio = i / stream_len
            color = brightest if i > stream_len-2 else (int(accent_color[0]*ratio), int(accent_color[1]*ratio), int(accent_color[2]*ratio))
            draw.text((x, y), random.choice(charset), font=font, fill=color)
    canvas.paste(img.convert("RGBA"), (border_size, border_size), img.convert("RGBA")); return canvas

def emoji_frame(img, border_size, base_color):
    w, h = img.width + 2 * border_size, img.height + 2 * border_size
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    emojis = ["😂", "👍", "🌟", "✨", "❤️", "😊", "🌈", "🎉", "🔥", "🚀", "💡", "💯", "✅", "🥳", "😎"]
    try:
        font_paths = ["/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf", "/System/Library/Fonts/Apple Color Emoji.ttc", os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts", "seguiemj.ttf")]
        font_path = next((p for p in font_paths if os.path.exists(p)), None)
        font = ImageFont.truetype(font_path, int(border_size*0.7)) if font_path else ImageFont.load_default()
    except Exception: font = ImageFont.load_default()
    step = int(font.getbbox("👍")[2] * 0.9)
    for x in range(0, w, step):
        for y in range(0, h, step):
            if x < border_size or x > w - border_size or y < border_size or y > h - border_size:
                draw.text((x, y), random.choice(emojis), font=font, embedded_color=True)
    canvas.paste(img.convert("RGBA"), (border_size, border_size), img.convert("RGBA")); return canvas

def advanced_geometric_frame(img, border_size, primary_color, accent_color):
    w, h = img.width + 2 * border_size, img.height + 2 * border_size
    canvas = Image.new("RGBA", (w, h), primary_color + (255,))
    draw = ImageDraw.Draw(canvas)
    for _ in range(int(border_size * 3)):
        x, y, size = random.randint(0, w), random.randint(0, h), random.randint(int(border_size*0.5), border_size*2)
        fill = accent_color + (random.randint(50, 150),); outline = darken_color(accent_color)+(random.randint(80, 200),)
        draw.polygon([(x, y), (x+size, y+size), (x, y+size*1.5), (x-size, y+size)], fill=fill, outline=outline)
    canvas.paste(img.convert("RGBA"), (border_size, border_size), img.convert("RGBA")); return canvas.filter(ImageFilter.GaussianBlur(radius=0.5))

def polygonal_mosaic_frame(img, border_size, primary_color, secondary_color):
    w, h = img.width + 2 * border_size, img.height + 2 * border_size
    canvas = Image.new("RGBA", (w, h), primary_color + (255,))
    draw = ImageDraw.Draw(canvas)
    for _ in range(int(border_size * 1.5)):
        color = random.choice([primary_color, secondary_color, darken_color(primary_color), lighten_color(secondary_color)])
        fill, outline = color + (random.randint(50, 180),), darken_color(color) + (random.randint(80, 220),)
        pts = []
        for _ in range(random.randint(3, 6)):
            px, py = random.randint(-border_size, w+border_size), random.randint(-border_size, h+border_size)
            if random.random() < 0.7:
                if random.random() < 0.5: px = random.choice([random.randint(-border_size, border_size), random.randint(w - border_size, w+border_size)])
                else: py = random.choice([random.randint(-border_size, border_size), random.randint(h-border_size, h+border_size)])
            pts.append((px, py))
        if len(pts) > 2: draw.polygon(pts, fill=fill, outline=outline, width=random.randint(1,3))
    canvas.paste(img.convert("RGBA"), (border_size, border_size), img.convert("RGBA")); return canvas.filter(ImageFilter.GaussianBlur(radius=0.8))

# --- NEW FRAME: Polaroid ---
def polaroid_frame(img, border_size, base_color):
    """Creates a classic polaroid-style frame."""
    side_padding, top_padding, bottom_padding = border_size, border_size, int(border_size * 2.5)
    w = img.width + (2 * side_padding)
    h = img.height + top_padding + bottom_padding
    canvas = Image.new("RGBA", (w, h), (245, 245, 240))
    shadow = Image.new("RGBA", img.size, (50, 50, 50, 100))
    canvas.paste(shadow, (side_padding + 5, top_padding + 5), shadow)
    canvas.paste(img.convert("RGBA"), (side_padding, top_padding))
    return canvas

# --- NEW FRAME: Grunge ---
def grunge_frame(img, border_size, base_color):
    """Creates a distressed, grungy-style border."""
    w, h = img.width + 2 * border_size, img.height + 2 * border_size
    frame_color = darken_color(base_color, 0.2)
    canvas = Image.new("RGBA", (w, h), frame_color)
    draw = ImageDraw.Draw(canvas)
    for _ in range(int(w * h * 0.1)):
        x, y = random.randint(0, w), random.randint(0, h)
        if not (x < border_size or x > w - border_size or y < border_size or y > h - border_size): continue
        scratch_color = lighten_color(frame_color, random.uniform(1.1, 1.5)) + (random.randint(20, 100),)
        draw.ellipse([x, y, x + random.randint(1, 4), y + random.randint(1, 4)], fill=scratch_color)
    canvas.paste(img.convert("RGBA"), (border_size, border_size), img.convert("RGBA"))
    return canvas


# ---------- Text Helpers ----------
def wrap_text(text, font, max_width, draw):
    words, lines = text.split(), []
    if not words: return [""]
    current = words[0]
    for w in words[1:]:
        if draw.textlength(current + " " + w, font=font) <= max_width: current += " " + w
        else: lines.append(current); current = w
    lines.append(current); return lines

def draw_text_with_outline(draw, xy, lines, font, fill=(255, 255, 255), outline=(0, 0, 0), outline_px=3):
    x_center, y_start = xy
    line_heights = [draw.textbbox((0, 0), line, font=font)[3] - draw.textbbox((0, 0), line, font=font)[1] for line in lines]
    current_y = y_start
    for i, line in enumerate(lines):
        line_width = draw.textbbox((0, 0), line, font=font)[2]
        line_x = x_center - line_width // 2
        for ox in range(-outline_px, outline_px + 1):
            for oy in range(-outline_px, outline_px + 1):
                if ox != 0 or oy != 0: draw.text((line_x + ox, current_y + oy), line, font=font, fill=outline)
        draw.text((line_x, current_y), line, font=font, fill=fill)
        current_y += line_heights[i] + 8


# ---------- Routes ----------
@app.route("/")
def home():
    return "PicShot — POST an image to /upload (form-data key 'image')"

@app.route("/upload", methods=["POST"])
def upload_image():
    if "image" not in request.files: return "Please upload an image (form-data key 'image')", 400
    file = request.files["image"]
    try: img_raw = Image.open(file.stream); img = Image.new("RGBA", img_raw.size); img.paste(img_raw)
    except Exception as e: return f"Invalid image: {e}", 400

    try:
        inputs = processor(images=img.convert("RGB"), return_tensors="pt").to(device)
        out = blip_model.generate(**inputs, max_length=40)
        theme_caption = processor.decode(out[0], skip_special_tokens=True)
    except Exception as e:
        print(f"BLIP model error: {e}"); theme_caption = "A beautiful scene"

    concept = get_short_concept(theme_caption)

    least, most = get_least_visible_color(img), get_most_visible_color(img)
    outer = darken_color(least, 0.8); inner = adjust_color(least, 1.2); accent = lighten_color(most, 1.2)
    border_size = max(40, int(min(img.width, img.height) * 0.08))

    style = random.choice([
        "splash", "gradient", "geometric", "pattern", "wave", "advanced_geometric",
        "polygonal_mosaic", "torn_paper", "sketchy", "filmstrip", "emoji", "digital_rain",
        "polaroid", "grunge"
    ])
    
    frame_map = {
        "splash": (paint_splash_frame, (img, border_size, inner)),
        "gradient": (soft_gradient_frame, (img, border_size, outer, inner)),
        "geometric": (geometric_frame, (img, border_size, inner)),
        "pattern": (pattern_frame, (img, border_size, inner)),
        "wave": (wave_frame, (img, border_size, inner)),
        "advanced_geometric": (advanced_geometric_frame, (img, border_size, outer, accent)),
        "polygonal_mosaic": (polygonal_mosaic_frame, (img, border_size, outer, accent)),
        "torn_paper": (torn_paper_frame, (img, border_size, outer)),
        "sketchy": (sketchy_lines_frame, (img, border_size, outer)),
        "filmstrip": (filmstrip_frame, (img, int(border_size * 0.8), outer)),
        "emoji": (emoji_frame, (img, border_size, outer)),
        "digital_rain": (digital_rain_frame, (img, border_size, outer, accent)),
        "polaroid": (polaroid_frame, (img, border_size, inner)),
        "grunge": (grunge_frame, (img, border_size, outer)),
    }
    func, args = frame_map.get(style, (soft_gradient_frame, (img, border_size, outer, inner)))
    framed = func(*args)

    draw = ImageDraw.Draw(framed)
    try:
        font_path = "DejaVuSans-Bold.ttf"; font_size = max(24, int(framed.width * 0.04))
        font = ImageFont.truetype(font_path, font_size)
    except IOError:
        font = ImageFont.load_default(); font_size = 30

    margin = int(framed.width * 0.08)
    lines = wrap_text(concept, font, framed.width - 2 * margin, draw)
    
    total_text_height = sum(draw.textbbox((0,0), l, font=font)[3] - draw.textbbox((0,0), l, font=font)[1] for l in lines) + (len(lines) - 1) * 8
    y_position = framed.height - total_text_height - int(framed.height * 0.04)

    draw_text_with_outline(draw, (framed.width // 2, y_position), lines, font,
                           fill=(255, 255, 255), outline=(0, 0, 0),
                           outline_px=max(1, int(font_size * 0.06)))

    out_io = io.BytesIO()
    framed.convert("RGB").save(out_io, "JPEG", quality=92)
    out_io.seek(0)
    return send_file(out_io, mimetype="image/jpeg")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
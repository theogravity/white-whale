from PIL import Image, ImageDraw, ImageFont
import os
out = "/out"
font = ImageFont.load_default(size=28) if hasattr(ImageFont, "load_default") else ImageFont.load_default()
# 1. a "screenshot" of code with a deliberate bug and a code word
im = Image.new("RGB", (1200, 700), (30, 30, 30)); d = ImageDraw.Draw(im)
lines = ["def total(items):", "    sum = 0", "    for i in range(len(items)):", "        sum += items[i + 1]", "    return sum", "", "# secret word: ORCHID-73", "print(total([1, 2, 3]))"]
for i, l in enumerate(lines): d.text((40, 40 + i * 70), l, fill=(220, 220, 220), font=font)
im.save(os.path.join(out, "code.png"))
# 2. a bar chart with labelled values
im = Image.new("RGB", (900, 600), "white"); d = ImageDraw.Draw(im)
vals = [("Mon", 12), ("Tue", 30), ("Wed", 18), ("Thu", 42), ("Fri", 25)]
for i, (n, v) in enumerate(vals):
    x = 100 + i * 150; d.rectangle([x, 500 - v * 9, x + 90, 500], fill=(60, 120, 200)); d.text((x + 20, 510), n, fill="black", font=font); d.text((x + 20, 500 - v * 9 - 40), str(v), fill="black", font=font)
d.text((100, 30), "Tickets closed per day", fill="black", font=font)
im.save(os.path.join(out, "chart.png"))
# 3. an RGBA PNG with transparency (text on transparent background) and a tiny one
im = Image.new("RGBA", (400, 200), (0, 0, 0, 0)); d = ImageDraw.Draw(im); d.text((20, 80), "TRANSPARENT 42", fill=(200, 0, 0, 255), font=font); im.save(os.path.join(out, "alpha.png"))
Image.new("RGB", (8, 8), (0, 160, 0)).save(os.path.join(out, "tiny_green.png"))
# 4. a JPEG photo-like gradient with a shape
im = Image.new("RGB", (1024, 768)); px = im.load()
for y in range(768):
    for x in range(1024): px[x, y] = (x * 255 // 1024, y * 255 // 768, 128)
d = ImageDraw.Draw(im); d.ellipse([300, 200, 700, 600], fill=(255, 255, 0)); im.save(os.path.join(out, "sun.jpg"), quality=90)
print(sorted(os.listdir(out)))

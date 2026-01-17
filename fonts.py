import os

directory = "/home/storage/andy/yasser_ocr/handwriting_fonts"
font_exts = (".ttf", ".otf", ".ttc", ".woff", ".woff2")

font_files = []

for root, _, files in os.walk(directory):
    for f in files:
        if f.lower().endswith(font_exts):
            font_files.append(os.path.join(root, f))

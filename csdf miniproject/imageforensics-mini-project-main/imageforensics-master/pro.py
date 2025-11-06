import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
from PIL import Image, ImageChops, ImageEnhance
import progressbar
from datetime import datetime
from PIL.ExifTags import TAGS

# =====================================================
# EXIF METADATA EXTRACTION
# =====================================================
def exif_metadata(file_path):
    print("Extracting metadata...")
    bar = progressbar.ProgressBar(maxval=10,
                                  widgets=[progressbar.Bar('=', '[', ']'), ' ', progressbar.Percentage()])
    bar.start()

    try:
        img = Image.open(file_path)
        info = img._getexif()
        bar.update(3)

        if info is None:
            print("No EXIF data found.")
            return

        for tag, value in info.items():
            decoded = TAGS.get(tag, tag)
            print(f"{decoded:25}: {value}")
        bar.update(10)

    except Exception as e:
        print(f"Error reading EXIF data: {e}")
    bar.finish()


# =====================================================
# ERROR LEVEL ANALYSIS (ELA)
# =====================================================
def ela(file_path, quality=90, block_size=8):
    print("Performing Error Level Analysis (ELA)...")
    bar = progressbar.ProgressBar(maxval=20,
                                  widgets=[progressbar.Bar('=', '[', ']'), ' ', progressbar.Percentage()])
    bar.start()

    try:
        original = Image.open(file_path).convert('RGB')
        bar.update(5)

        # Compress and reload the image
        temp_path = "temp_ela.jpg"
        original.save(temp_path, 'JPEG', quality=quality)
        compressed = Image.open(temp_path)
        bar.update(10)

        # Compute difference
        diff = ImageChops.difference(original, compressed)
        extrema = diff.getextrema()
        max_diff = max([ex[1] for ex in extrema])
        scale = 255.0 / max_diff if max_diff != 0 else 1
        diff = ImageEnhance.Brightness(diff).enhance(scale)
        bar.update(15)

        # Show result
        plt.imshow(diff)
        plt.title("Error Level Analysis (ELA) Result")
        plt.axis('off')
        plt.show()
        bar.finish()
        os.remove(temp_path)
    except Exception as e:
        print(f"ELA Error: {e}")


# =====================================================
# NOISE VARIANCE ANALYSIS
# =====================================================
def noise_analysis(file_path):
    print("Performing Noise Variance Analysis...")
    bar = progressbar.ProgressBar(maxval=10,
                                  widgets=[progressbar.Bar('=', '[', ']'), ' ', progressbar.Percentage()])
    bar.start()

    img = cv.imread(file_path, cv.IMREAD_GRAYSCALE)
    if img is None:
        print("Invalid image file.")
        return
    bar.update(3)

    noise = cv.Laplacian(img, cv.CV_64F).var()
    print(f"Noise Variance: {noise:.2f}")
    bar.update(10)
    bar.finish()

    plt.imshow(img, cmap='gray')
    plt.title("Noise Analysis")
    plt.show()


# =====================================================
# CFA (DE-MOSAICING ARTIFACT) ANALYSIS — FIXED VERSION
# =====================================================
def cfa_tamper_detection(file_path):
    print("Analyzing CFA (Demosaicing Artifacts)...")

    # Initialize and start progress bar
    bar = progressbar.ProgressBar(maxval=20,
                                  widgets=[progressbar.Bar('=', '[', ']'), ' ', progressbar.Percentage()])
    bar.start()   # ✅ FIX: Start before any updates!

    # Load image in grayscale
    img = cv.imread(file_path, cv.IMREAD_GRAYSCALE)
    if img is None:
        print("❌ Invalid image file or path.")
        bar.finish()
        return

    bar.update(5)

    # Perform FFT analysis to detect demosaicing artifacts
    freq = np.fft.fftshift(np.fft.fft2(img))
    magnitude_spectrum = 20 * np.log(np.abs(freq) + 1)

    bar.update(15)

    # Show result
    plt.imshow(magnitude_spectrum, cmap='gray')
    plt.title("CFA Demosaicing Artifact Analysis")
    plt.axis('off')
    plt.show()

    bar.update(20)
    bar.finish()



# =====================================================
# COPY-MOVE DETECTION (Basic Block Matching)
# =====================================================
def copy_move_detection(file_path):
    print("Performing Copy-Move Forgery Detection...")
    bar = progressbar.ProgressBar(maxval=20,
                                  widgets=[progressbar.Bar('=', '[', ']'), ' ', progressbar.Percentage()])
    bar.start()

    img = cv.imread(file_path)
    if img is None:
        print("Invalid image file.")
        return
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    bar.update(5)

    orb = cv.ORB_create()
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    bar.update(10)

    if descriptors is None or len(descriptors) < 2:
        print("Not enough keypoints for analysis.")
        return

    bf = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True)
    matches = bf.match(descriptors, descriptors)
    matches = sorted(matches, key=lambda x: x.distance)
    bar.update(15)

    matched_img = cv.drawMatches(img, keypoints, img, keypoints, matches[:50], None, flags=2)
    plt.imshow(cv.cvtColor(matched_img, cv.COLOR_BGR2RGB))
    plt.title("Copy-Move Forgery Detection")
    plt.axis('off')
    plt.show()

    bar.finish()


# =====================================================
# MAIN ENTRY POINT
# =====================================================
def main():
    parser = argparse.ArgumentParser(description="Image Forensics Mini Project")
    parser.add_argument("-exif", dest="exif", help="Extract metadata", action="store_true")
    parser.add_argument("-ela", dest="ela", help="Perform ELA analysis", action="store_true")
    parser.add_argument("-noise", dest="noise", help="Noise analysis", action="store_true")
    parser.add_argument("-cf", dest="cfa", help="CFA artifact detection", action="store_true")
    parser.add_argument("-cm", dest="copymove", help="Copy-move forgery detection", action="store_true")
    parser.add_argument("datafile", help="Input image file")
    parser.add_argument("--quality", type=int, default=90)
    parser.add_argument("--blocksize", type=int, default=8)
    args = parser.parse_args()

    if args.exif:
        exif_metadata(args.datafile)
    elif args.ela:
        ela(args.datafile, args.quality, args.blocksize)
    elif args.noise:
        noise_analysis(args.datafile)
    elif args.cfa:
        cfa_tamper_detection(args.datafile)
    elif args.copymove:
        copy_move_detection(args.datafile)
    else:
        print("No valid operation selected. Use -h for help.")


if __name__ == "__main__":
    main()

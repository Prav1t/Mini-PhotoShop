CMPT 365 Project 2: Mini-Photoshop
Pravit Hundal (301637873)

Requirements
  Python 3.8 or newer with Tkinter (included in the python.org installers for Mac and Windows).
  No other packages are needed to run the program.

Run
  python3 mini_photoshop.py        (Mac / Linux)
  python mini_photoshop.py         (Windows)

Use
  Core Operations > Open File          choose a 24-bit uncompressed .bmp
  Core Operations > Ordered Dithering  grayscale and 4x4 Bayer dither, side by side
  Core Operations > Auto Level         original and auto-leveled image, side by side
  Core Operations > DCT of Y Channel   Y channel and its 8x8 block DCT, side by side
  Core Operations > Exit               close the program

Optional tests (not needed to run the app)
  pip install pillow numpy
  python3 verify.py path/to/*.bmp
  Compares the BMP parser with Pillow, grayscale with the luma formula,
  the DCT with a NumPy matrix DCT and its inverse, and prints auto level
  histogram limits and dithering brightness.

Files
  mini_photoshop.py   the application (BMP parser, all image processing, GUI)
  verify.py           test script used to check the results
  samples/            test images

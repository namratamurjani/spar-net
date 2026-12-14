
import glob
import os
import numpy as np
from astropy.io import fits

folders = ["Calibration_frames", "fits_sample"]

for folder in folders:
    print("\n", "=" * 60)
    print("FOLDER:", folder)

    files = glob.glob(folder + "/**/*.fit", recursive=True)
    files += glob.glob(folder + "/**/*.fits", recursive=True)

    for path in sorted(set(files)):
        try:
            with fits.open(path) as hdul:
                h = hdul[0].header
                data = hdul[0].data

                print("\nFILE:", os.path.basename(path))
                print("SHAPE:", data.shape if data is not None else None)

                for key in [
                    "OBJECT", "IMAGETYP", "EXPTIME",
                    "CCD-TEMP", "GAIN", "FILTER",
                    "DATE-OBS", "BUNIT"
                ]:
                    print(key, "=", h.get(key, "Missing"))

        except Exception as e:
            print("ERROR:", path, e)

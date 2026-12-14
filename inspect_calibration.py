
import zipfile
import os
import io
from astropy.io import fits

zip_path = os.path.join(
    os.environ["USERPROFILE"],
    "Downloads",
    "Cosmothon_2026_Dataset.zip"
)

with zipfile.ZipFile(zip_path) as archive:
    for name in archive.namelist():
        if "master_dark.fit" in name.lower() or "master_flat.fit" in name.lower():
            print("\n" + "=" * 50)
            print("FILE:", name)

            data = archive.read(name)
            print("SIZE:", len(data))
            print("FIRST 80 BYTES:", repr(data[:80]))

            try:
                with fits.open(io.BytesIO(data)) as hdul:
                    hdul.info()
                    image = hdul[0].data

                    if image is not None:
                        print("SHAPE:", image.shape)
                        print("DTYPE:", image.dtype)
                        print("MIN:", image.min())
                        print("MAX:", image.max())

                    for key in [
                        "IMAGETYP", "EXPTIME", "CCD-TEMP",
                        "GAIN", "FILTER"
                    ]:
                        print(key, ":", hdul[0].header.get(key, "N/A"))

            except Exception as error:
                print("FITS READ ERROR:", error)

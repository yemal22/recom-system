from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

DATA = Path(__file__).resolve().parent / "data"
URL = "https://files.grouplens.org/datasets/movielens"


def download(name):
    folder = DATA / name
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder / f for f in ("ratings.csv", "movies.csv")]
    missing = [f for f in files if not f.is_file() or not f.stat().st_size]
    if not missing:
        print(f"{name} already available")
        return

    print(f"Downloading {name}...")
    with TemporaryDirectory(dir=DATA) as tmp:
        archive, _ = urlretrieve(f"{URL}/{name}.zip", Path(tmp) / "data.zip")
        with ZipFile(archive) as z:
            for file in missing:
                extracted = Path(z.extract(f"{name}/{file.name}", tmp))
                if not extracted.stat().st_size:
                    raise ValueError(f"Empty file: {file.name}")
                extracted.replace(file)
    print(f"{name} ready")


if __name__ == "__main__":
    download("ml-latest-small")
    download("ml-32m")

import hashlib
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class ImageFolderDataset(Dataset):
    def __init__(self, root: str, image_size: int = 256, max_items: Optional[int] = None):
        self.root = Path(root)
        self.paths = sorted([p for p in self.root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])
        if max_items is not None:
            self.paths = self.paths[:max_items]
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        image = Image.open(path).convert("RGB")
        return self.transform(image)


class PairedImageFolderDataset(Dataset):
    def __init__(self, raw_dir: str, ref_dir: str, image_size: int = 256, max_items: Optional[int] = None):
        self.raw_dir = Path(raw_dir)
        self.ref_dir = Path(ref_dir)

        raw_files = {p.name: p for p in self.raw_dir.iterdir() if p.is_file()}
        ref_files = {p.name: p for p in self.ref_dir.iterdir() if p.is_file()}

        common_names = sorted(set(raw_files.keys()) & set(ref_files.keys()))
        if max_items is not None:
            common_names = common_names[:max_items]

        self.pairs = [(raw_files[name], ref_files[name]) for name in common_names]
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple:
        raw_path, ref_path = self.pairs[idx]
        raw_img = Image.open(raw_path).convert("RGB")
        ref_img = Image.open(ref_path).convert("RGB")
        return self.transform(raw_img), self.transform(ref_img)


class AESPairedDataset(Dataset):
    def __init__(self, raw_dir: str, ref_dir: str, image_size: int = 256, key_size_bits: int = 256):
        try:
            from Crypto.Cipher import AES  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError("pycryptodome is required for AESPairedDataset") from exc

        self.AES = AES
        self.key_size_bits = key_size_bits
        self.raw_dir = Path(raw_dir)
        self.ref_dir = Path(ref_dir)

        raw_files = {p.name: p for p in self.raw_dir.iterdir() if p.is_file()}
        ref_files = {p.name: p for p in self.ref_dir.iterdir() if p.is_file()}
        common_names = sorted(set(raw_files.keys()) & set(ref_files.keys()))
        self.pairs = [(raw_files[name], ref_files[name]) for name in common_names]

        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )

    def _nonce_from_name(self, name: str) -> bytes:
        digest = hashlib.sha256(name.encode("utf-8")).digest()
        return digest[:8]

    def _key_from_name(self, name: str) -> bytes:
        digest = hashlib.sha256(name.encode("utf-8")).digest()
        return digest[: self.key_size_bits // 8]

    def _aes_encrypt(self, img: torch.Tensor, name: str) -> torch.Tensor:
        key = self._key_from_name(name)
        nonce = self._nonce_from_name(name)
        cipher = self.AES.new(key, self.AES.MODE_CTR, nonce=nonce)

        img_u8 = (img * 255.0).round().clamp(0, 255).byte().cpu().numpy()
        data = img_u8.tobytes()
        enc = cipher.encrypt(data)
        enc_arr = torch.from_numpy(np.frombuffer(enc, dtype=np.uint8).reshape(img_u8.shape))
        return enc_arr.float() / 255.0

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple:
        raw_path, ref_path = self.pairs[idx]
        raw_img = Image.open(raw_path).convert("RGB")
        ref_img = Image.open(ref_path).convert("RGB")
        raw_t = self.transform(raw_img)
        ref_t = self.transform(ref_img)
        enc_t = self._aes_encrypt(raw_t, raw_path.name)
        return enc_t, ref_t

import csv
import json
import os
from typing import Optional


class ResultStore:
    def __init__(self, path: str, fieldnames: list[str], mode: str = "a"):
        self.path = path
        self.fieldnames = fieldnames
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._file = open(path, mode, newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=fieldnames)
        if mode == "w" or self._file.tell() == 0:
            self._writer.writeheader()
            self._file.flush()

    def write(self, row: dict) -> None:
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "ResultStore":
        return self

    def __exit__(self, *args) -> None:
        self.close()


class JsonResultStore:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._data: list[dict] = []
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
            except (json.JSONDecodeError, IOError):
                self._data = []
        self._file = open(path, "w", encoding="utf-8")

    def write(self, row: dict) -> None:
        self._data.append(row)
        self._file.seek(0)
        self._file.truncate(0)
        json.dump(self._data, self._file, ensure_ascii=False, indent=2)
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "JsonResultStore":
        return self

    def __exit__(self, *args) -> None:
        self.close()

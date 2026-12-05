from typing import Any
from pydantic import BaseModel, Field


class FolderInput(BaseModel):
    name: str = Field(min_length=1, max_length=120)

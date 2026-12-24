"""One vocabulary shared by annotators, providers, student and evaluation."""

from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator

Theme = Literal[
    "software", "durability", "connectivity", "comfort", "sound_mic",
    "sensor_clicks", "switches", "lighting", "value", "support",
    "other", "no_complaint",
]
THEMES = get_args(Theme)
BRANDS = ("Corsair", "Logitech", "Razer", "SteelSeries", "HyperX")
TYPES = ("keyboard", "mouse", "headset")


class Labels(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    themes: list[Theme] = Field(min_length=1, max_length=len(THEMES) - 1)

    @field_validator("themes")
    @classmethod
    def check_set(cls, themes: list[Theme]) -> list[Theme]:
        if len(themes) != len(set(themes)):
            raise ValueError("Duplicate themes")
        if "no_complaint" in themes and len(themes) != 1:
            raise ValueError("no_complaint must stand alone")
        return sorted(themes, key=THEMES.index)


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    review_id: str = Field(min_length=1)
    title: str
    text: str = Field(min_length=1)
    product_type: Literal["keyboard", "mouse", "headset"]

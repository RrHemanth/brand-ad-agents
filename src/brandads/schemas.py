from pydantic import BaseModel, Field

SLOGAN_RULE = (
    "The brand's standing tagline: a short phrase that represents the brand as a whole "
    "and would still make sense next to the logo in any campaign. "
    "NOT a campaign headline, product promo, price offer or seasonal message. "
    "Copied exactly as written on the site; null if there is none or you are unsure."
)


class BrandProfile(BaseModel):
    summary: str = Field(description="One sentence: what the brand sells, and to whom.")
    slogan: str | None = Field(None, description=SLOGAN_RULE)
    colors: list[str] = Field(description="2-3 brand identity colors as hex, e.g. '#006242'.")
    tone: list[str] = Field(description="2-4 adjectives describing the brand's voice.")
    products: list[str] = Field(description="3-6 featured products, names exactly as written on the site.")
    homepage_feature: str = Field(description="What the first main section of the homepage promotes.")


class BrandLabel(BrandProfile):
    id: str
    snapshot_date: str
    brief: str
    brief_should_mention: list[str]
from pydantic import BaseModel


class BrandLabel(BaseModel):
    id: str
    snapshot_date: str
    summary: str
    slogan: str | None = None
    colors: list[str]
    tone: list[str]
    products: list[str]
    homepage_feature: str
    brief: str
    brief_should_mention: list[str]
from pydantic import BaseModel

class Task1Request(BaseModel):
    lyrics: str
    prompt: str
    duration: int = 15


class Task1Response(BaseModel):
    status: str
    output_file: str

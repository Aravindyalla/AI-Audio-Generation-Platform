from src.musicgen.generate_music import generate_music

prompt = "romantic slow bollywood instrumental, soft piano"

generate_music(
    prompt=prompt,
    duration=10,
    output_path="outputs/music/task1_music"
)

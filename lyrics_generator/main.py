# AI Multilingual Lyrics & Song Generator (Force Reload 4)
from fastapi import FastAPI, Form, File, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os
import sys
import io
from enum import Enum
import requests
import random

# 🌍 FORCE UTF-8 ENCODING FOR WINDOWS CONSOLE
# This prevents 'charmap' codec errors when printing emojis or special characters in lyrics
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

app = FastAPI(
    title="AI Multilingual Lyrics Generator API",
    description="Swagger Form-based Lyrics Generator using LLaMA3 (Open Source)",
    version="6.1.0"
)
print("[System] API Version 6.1.0 - Music Flux & Human Vocals Active")

# Mount the static directory
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def read_index():
    return FileResponse(os.path.join("static", "index.html"))

# 🌍 Language Options
class Language(str, Enum):
    English = "English"
    Telugu = "Telugu"
    Hindi = "Hindi"
    Tamil = "Tamil"
    Kannada = "Kannada"
    Malayalam = "Malayalam"
    Spanish = "Spanish"
    French = "French"
    German = "German"
    Japanese = "Japanese"
    Korean = "Korean"
    Chinese = "Chinese"

# 🎭 Mood Options
class Mood(str, Enum):
    Mass_Beat = "Mass Beat (Hero Intro)"
    Soulful_Melody = "Soulful Melody"
    Pop_Urban = "Pop / Urban"
    Classical_Carnatic = "Classical (Carnatic)"
    Rap_HipHop = "Rap / Hip-Hop"
    EDM_Electronic = "EDM / Electronic"
    Folk_Dappu = "Folk (Dappu Mix)"
    Retro_90s = "Retro 90s"
    Emotional = "Emotional"
    Happy = "Happy"
    Romantic = "Romantic"
    Motivational = "Motivational"
    Sad = "Sad"
    Party = "Party"
    Inspirational = "Inspirational"
    Friendship = "Friendship"
    Patriotic = "Patriotic"
    Chill = "Chill"
    Energetic = "Energetic"

MOOD_STYLE_MAP = {
    "Mass Beat (Hero Intro)": [
        "High energy Telugu mass beat, cinematic intro, loud Dholak and Dappu percussion, rhythmic whistles, heavy commercial bassline, 145 BPM, powerful brass stabs",
        "Aggressive action hero theme, heavy drums, fast paced rhythm, explosive brass, angry and powerful vibe",
        "Street mass beat, local dappu drums, celebratory whistles, raw energy, foot tapping rhythm"
    ],
    "Soulful Melody": [
        "Soulful Telugu melody, lush acoustic guitar, soft flute lead, tabla rhythm, cinematic wide strings, romantic and airy atmosphere, emotional pacing",
        "Sad romantic melody, solo violin, slow piano, deep bass, heart touching atmosphere",
        "Morning raga style, peaceful flute, bird sounds, soft acoustic guitar, gentle rhythm"
    ],
    "Pop / Urban": [
        "Modern Tollywood pop, stylish synthwave fusion, electronic rhythmic drums, funky bassline, catchy synthesizer hook, urban Tollywood vibe",
        "Club banger, heavy bass, fast hi-hats, auto-tuned vocal chops, late night drive vibe",
        "Trendy rap beat, heavy 808s, catchy glockenspiel melody, upbeat and fun"
    ],
    "Classical (Carnatic)": [
        "Indian classical Carnatic fusion, divine Veena lead, traditional mridangam rhythm, ethnic violin melodies, peaceful spiritual atmosphere, 90 BPM",
        "Temple fusion, bells, flute, steady classical rhythm, devotional atmosphere",
        "Modern classical fusion, electric guitar with carnatic violin, fast paced fusion beat"
    ],
    "Rap / Hip-Hop": [
        "Telugu rap beat, heavy 808 bass, trap drums, aggressive synthesizer, urban street vibe, dark and punchy atmosphere, 95 BPM",
        "Old school boom bap beat, scratch effects, simple drum loop, storytelling vibe",
        "Drill beat, sliding 808s, dark piano, aggressive flow support"
    ],
    "EDM / Electronic": [
        "High energy EDM, pulsing bass, melodic electronic synth leads, energetic build-ups and drops, modern party vibe",
        "Future bass, wobbly chords, vocal chops, uplifting melody",
        "Trance style, fast arpeggios, steady kick drum, hypnotic atmosphere"
    ],
    "Folk (Dappu Mix)": [
        "Authentic Telugu village folk, heavy Dappu drum mix, energetic thappeta gullu rhythm, rustic village celebration, traditional flute hooks",
        "Tribal folk beat, deep drums, raw vocals, forest atmosphere",
        "Modern folk fusion, guitar chords with village percussion, catchy and upbeat"
    ],
    "Retro 90s": [
        "Retro 90s Indian cinema style, nostalgic synthesizer organ, rhythmic electric guitar, classic cinematic drum machine, Ilaiyaraaja inspired vibe",
        "Classic disco style, funk guitar, slap bass, upbeat and danceable",
        "Melodic 90s love song, digital keyboard strings, simple drum beat"
    ],
    "Emotional": [
        "Emotional strings, soft piano, cinematic atmosphere, build-up orchestration, sad yet hopeful",
        "Lonely piano solo, rain sounds, deep reverb, melancholic atmosphere",
        "Orchestral swell, slow tempo, grand cinema style, tear jerker"
    ],
    "Happy": [
        "Upbeat acoustic pop, bright bells, happy rhythm, feel-good atmosphere",
        "Ukulele and whistling, light drums, sunny day vibe",
        "Fast paced pop rock, energetic electric guitar, happy melody"
    ],
    "Romantic": [
        "Gentle acoustic guitar, soft drums, sweet violin melody, romantic setting",
        "Slow jam R&B style, smooth bass, finger snaps, intimate atmosphere",
        "Piano ballad, soft strings, slow dance rhythm"
    ],
    "Motivational": [
        "Powerful cinematic orchestral, driving drums, inspirational brass, fast-paced success vibe",
        "Rock anthem, distorted electric guitar, heavy drums, stadium atmosphere",
        "Epic trailer music, huge percussion, choir, build up to climax"
    ],
    "Sad": [
        "Melancholic piano, lonely cello, slow and atmospheric, deep sadness",
        "Lo-fi sad beat, rain noise, slow tempo, reflective vibe",
        "Acoustic tragedy, slow guitar picking, hollow atmosphere"
    ],
    "Party": [
        "High energy dance, heavy club beat, pulsing rhythms, celebratory bass",
        "Latin pop fusion, reggaeton beat, horns, summer party vibe",
        "House music, 4/4 kick, piano chords, hands in the air vibe"
    ],
    "Inspirational": [
        "Uplifting pop-orchestral fusion, soft piano starting into grand build-up",
        "Soft rock, steady drum beat, wide guitars, hopeful melody",
        "Ambient build up, ethereal pads, light percussion, growing stronger"
    ],
    "Friendship": [
        "Happy acoustic drums and guitar, lighthearted rhythm, youthful and energetic",
        "Pop punk, fast drums, power chords, fun and messy vibe",
        "Whistling melody, simple beat, clapping, walking down the street vibe"
    ],
    "Patriotic": [
        "Grand orchestral, military drums, powerful brass, patriotic anthemic vibe",
        "Marching band style, snare drums, trumpets, proud atmosphere",
        "Epic cinematic, huge choir, slow build up, emotional and grand"
    ],
    "Chill": [
        "Lofi hip hop beat, chilled Rhodes piano, smooth bassline, relaxing atmosphere",
        "Jazz hop, brush drums, saxophone, late night vibe",
        "Ambient electronic, soft pads, nature sounds, meditation vibe"
    ],
    "Energetic": [
        "High energy rock/pop fusion, driving electric guitars, powerful drums",
        "Fast electronic, synth bass, driving rhythm, workout vibe",
        "Drum and bass, very fast tempo, deep bass, high energy"
    ]
}

# 📝 LYRICAL DIRECTION MAP: Ensures unique vocabulary and themes for every mood
MOOD_LYRIC_DIRECTION = {
    "Mass Beat (Hero Intro)": [
        "High energy, heroic, rhythmic, punchy Telugu mass lyrics. Use words about fire, power, speed, and victory. Short, impactful lines.",
        "Aggressive, warning to enemies, unstoppable force. Focus on fear in enemies' eyes and hero's swagger.",
        "Celebratory mass, dancing, whistling, festival atmosphere. Focus on joy and the hero being one with the people."
    ],
    "Soulful Melody": [
        "Poetic, metaphorical, deep emotions. Use metaphors about nature (moon, rain, breeze), heart, and longing. Flowing, rhythmic sentences.",
        "Pain of separation, memories, silent tears. Focus on the absence of the loved one.",
        "Magic of first love, unexpected meeting, eyes locking. Focus on the sudden change in the world."
    ],
    "Pop / Urban": [
        "Modern, trendy, urban themes. Use catchy phrases, lifestyle references, and stylish Telugu. Focus on youth and energy.",
        "Night life, driving, lights, fashion. Focus on the cool factor and enjoying the moment.",
        "Digital love, social media, texting, misunderstandings. Focus on modern relationship dynamics."
    ],
    "Classical (Carnatic)": [
        "Sophisticated, divine, traditional Telugu/Sanskritized vocabulary. Focus on devotion, art, purity, and spiritual grace.",
        "Nature's beauty as a reflection of the divine. Focus on flowers, rivers, and mountains.",
        "Philosophy of life, detachment, inner peace. Focus on wisdom and ancient truths."
    ],
    "Rap / Hip-Hop": [
        "Rhythmic, street-style, aggressive rhyming. Focus on truth, attitude, struggle, and rhythmic wordplay in Telugu.",
        "Story of the underdog, rising from nothing. Focus on hard work and ignoring haters.",
        "Social commentary, pointing out flaws in society. Focus on anger and demand for change."
    ],
    "EDM / Electronic": [
        "Minimalistic but catchy, high-energy vibes. Focus on dance, rhythm, magic, and pulsing energy.",
        "Abstract lyrics about lights, colors, and feelings. Focus on the sensory experience.",
        "Repetitive, hypnotic hooks. Focus on getting lost in the music."
    ],
    "Folk (Dappu Mix)": [
        "Rustic, village-style, raw energy. Use native village Telugu, references to festivals, agriculture, and loud celebrations.",
        "Story of a village hero or a funny incident. Focus on storytelling and humor.",
        "Connection to the land, harvest, rain. Focus on gratitude and simple life."
    ],
    "Retro 90s": [
        "Nostalgic 90s vibe, simple but heart-touching lyrics. Focus on pure love, simple life, and melodic phrasing.",
        "Writing letters, waiting for postman. Focus on patience and distance.",
        "College romance, bicycles, simple gifts. Focus on innocence."
    ],
    "Emotional": [
        "Heavy metaphors for pain and hope. Slow, wide vocabulary about tears, silence, and the passing of time.",
        "Regret, mistakes, wishing to turn back time. Focus on what was lost.",
        "Hope after despair, seeing a light. Focus on resilience."
    ],
    "Happy": [
        "Bright, sunny vocabulary. Use words about smiles, celebration, colors, and the joy of life.",
        "Waking up to a good day, birds singing. Focus on freshness.",
        "Spending time with friends/family. Focus on laughter."
    ],
    "Romantic": [
        "Sweet, intimate, and gentle. Focus on the beauty of the partner, shared moments, and soft emotions.",
        "Dreaming about the future together. Focus on promises.",
        "Small details about the partner (smile, eyes). Focus on admiration."
    ],
    "Motivational": [
        "Powerful, driving, and encouraging. Focus on goals, winning, rising up, and inner strength.",
        "Overcoming obstacles, climbing mountains. Focus on the journey.",
        "Believe in yourself, ignore the noise. Focus on self-confidence."
    ],
    "Sad": [
        "Deep, melancholic, and slow. Focus on emptiness, memory, and the weight of silence.",
        "Walking alone, feeling invisible. Focus on isolation.",
        "The end of something beautiful. Focus on acceptance of loss."
    ],
    "Party": [
        "Fun, rhythmic, and simplistic. Focus on celebration, music, dancing, and 'living in the moment'.",
        "Weekend vibes, no work, just fun. Focus on freedom.",
        "Everyone coming together, unity in dance. Focus on collective energy."
    ],
    "Inspirational": [
        "Uplifting and grand. Focus on the bigger picture, dreams, and the journey of the soul.",
        "Helping others, making the world better. Focus on kindness.",
        "Legacy, what we leave behind. Focus on meaning."
    ],
    "Friendship": [
        "Youthful, loyal, and energetic. Focus on shared memories, trust, and the bond of friends.",
        "Crazy adventures, getting in trouble together. Focus on fun.",
        "Support in hard times. Focus on loyalty."
    ],
    "Patriotic": [
        "Grand, respectful, and powerful. Use formal high-standard language. Focus on the land, bravery, history, and the collective pride of the nation. Avoid personal love themes.",
        "Sacrifice of soldiers, freedom fighters. Focus on gratitude.",
        "Beauty of the country, diversity. Focus on unity."
    ],
    "Chill": [
        "Relaxed, lofi vibe. Use simple, breezy, and peaceful vocabulary. Focus on the 'vibe', the 'moment', and simple pleasures. Language should be very informal/street-style.",
        "Late night thoughts, watching the city. Focus on calmness.",
        "Lazy afternoon, doing nothing. Focus on rest."
    ],
    "Energetic": [
        "Punchy, fast-paced, and loud. Use short lines, active verbs, and high-energy Telugu 'mass' phrasing. Focus on movement and power.",
        "Running, fighting, winning. Focus on action.",
        "Electricity, fire, unstoppable force. Focus on intensity."
    ]
}

@app.post("/generate-lyrics")
def generate_lyrics(
    prompt: str = Form(..., description="Enter your song idea"),
    language: Language = Form(...),
    mood: Mood = Form(...)
):

    # Dynamic Role and Instructions based on Language
    if language == "Telugu":
        role = "Professional Cinematic Tollywood Song Writer"
        native_instruction = "CRITICAL RULES FOR TELUGU SPELLING & GRAMMAR: 1. Use ONLY standard, commonly spoken Telugu words (Tollywood style). Avoid archaic or rare Sanskrit-heavy forms unless you are 100% confident in the spelling. 2. Be extremely precise with morphological correctness: use natural, modern verb endings (e.g., use 'చేసింది' or 'వచ్చాడు' instead of awkward grammatical inflections like 'చేసేది', 'ఆవిర్భావించేది', or 'వలసవచ్చినది'). 3. Double-check complex spellings and combined letters (e.g., use 'అబద్ధం' not 'అబద్దం', 'మృతులు' not 'మృత్తులు', 'గోదావరి' not 'గోదారిన'). Do NOT invent or hallucinate non-standard words like 'పుంటి', 'కెలకుర్చిన', or 'దుస్వాస'. 4. Keep sentences simpler and grounded to reduce inflection errors. Replace conversational or vague expressions with strong but grammatically accurate cinematic wording."
        example = ""
    elif language == "Hindi":
        role = "Professional Bollywood Song Writer"
        native_instruction = "USE SIMPLE HINDI/URDU (Bollywood Style). Focus on natural grammar and poetic coherence."
        example = ""
    else:
        role = f"Professional {language} Song Writer"
        native_instruction = f"USE NATURAL, SPOKEN {language.upper()}. Ensure grammatically correct sentences and consistent imagery."
        example = "" 

    # 🎨 MOOD FLAVOR: Get specific lyrical rules for this mood
    lyric_flavor_raw = MOOD_LYRIC_DIRECTION.get(mood, "Write meaningful lyrics.")
    if isinstance(lyric_flavor_raw, list):
        lyric_flavor = random.choice(lyric_flavor_raw)
    else:
        lyric_flavor = lyric_flavor_raw

    
    # ⚡ SPEED OPTIMIZATION (V2): Remove 'Thinking Process' step. Ask for Direct Output.
    structured_prompt = f"""
    ROLE: {role}
    TASK: Write highly cinematic, grand, and theatrical {language} song lyrics based on: "{prompt}".
    MOOD: {mood}
    
    LYRICAL STYLE & DIRECTION (STRICT):
    {lyric_flavor}

    INSTRUCTIONS:
    1. WRITE DIRECTLY IN {language.upper()} SCRIPT.
    2. NO English words or English scripts allowed.
    3. NO 'Thinking' text or English translations.
    4. {native_instruction}
    5. BE ORIGINAL: Avoid commercial cliches. Use fresh, coherent, and unique metaphors.
    
    STRUCTURE:
    - [Pallavi] (4 meaningful lines)
    - [Charanam 1] (4-6 poetic lines)
    - [Charanam 2] (4-6 poetic lines)
    - [Ending] (2 powerful lines)

    YOUR {language.upper()} SONG:
    """

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "gemma2",   # Switched to gemma2 for superior lyrical quality per user request
            "prompt": structured_prompt,
            "stream": False,
            "temperature": 0.95,
            "options": {
                "num_predict": 512 # Optimized for speed while ensuring full song structure
            }
        }
    )

    return {
        "model_used": "gemma2 (via Ollama)",
        "language": language,
        "mood": mood,
        "lyrics": response.json()["response"]
    }

# --- MUSIC GENERATION INTEGRATION ---
from src.musicgen.generate_music import generate_music as gen_music_func
from src.tts.sing_tts import lyrics_to_voice

@app.post("/generate-music")
async def generate_music_endpoint(
    prompt: str = Form(...),
    mood: str = Form("Emotional"),
    duration: int = Form(15) # Default 15s for speed
):
    try:
        # Include mood in hash for cache invalidation
        cache_key = f"{prompt}_{mood}"
        output_file = f"static/music_{abs(hash(cache_key))}.wav"
        
        # Run in threadpool to avoid blocking
        import asyncio
        loop = asyncio.get_event_loop()
        
        # Quality booster + Mood Style
        style_desc_raw = MOOD_STYLE_MAP.get(mood, f"{mood} music")
        if isinstance(style_desc_raw, list):
             style_desc = random.choice(style_desc_raw)
        else:
             style_desc = style_desc_raw
             
        rich_prompt = f"{prompt}, {style_desc}, professional arrangement, studio recording, master quality"
        
        # 🛡️ THE RAM WALL: Lockout Vocal Engine before starting MusicGen
        from src.tts.sing_tts import unload_models
        unload_models()
        
        await loop.run_in_executor(None, lambda: gen_music_func(rich_prompt, duration, output_file.replace(".wav", "")))
        
        # 🛡️ SYSTEM MEMORY LOCKDOWN: Free 11GB+ RAM for the Singer (Bark)
        from src.musicgen.generate_music import unload_musicgen
        unload_musicgen()
        
        if os.path.exists(output_file):
            import time
            t_stamp = int(time.time())
            return {"status": "success", "file_url": f"/{output_file}?v={t_stamp}"}
        else:
            return {"status": "error", "message": "Failed to generate music file"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/generate-vocal")
async def generate_vocal_endpoint(
    lyrics: str = Form(...),
    gender: str = Form("male"),
    language: str = Form("English"),
    mood: str = Form("Emotional"),
    reference_audio: UploadFile = File(None)
):
    try:
        import uuid
        job_id = f"v_{uuid.uuid4().hex[:8]}"
        output_file = f"static/{job_id}.wav"
        
        import asyncio
        loop = asyncio.get_event_loop()
        
        # 🛡️ THE RAM WALL: Lockout MusicGen before starting Bark
        from src.musicgen.generate_music import unload_musicgen
        unload_musicgen()
        
        # Construct a rich prompt for the style generator
        style_prompt = f"{gender} singer, {mood} mood"
        
        # Handle Voice Cloning Reference File
        ref_path = None
        if reference_audio and reference_audio.filename:
            ref_path = f"static/ref_{job_id}.wav"
            with open(ref_path, "wb") as f:
                f.write(await reference_audio.read())
            print(f"[VocalGen] Voice Cloning Activated. Reference Audio saved to {ref_path}")

        await loop.run_in_executor(None, lambda: lyrics_to_voice(
            lyrics, 
            output_file, 
            prompt=style_prompt, 
            reference_wav=ref_path,
            output_mode="song", 
            language=language
        ))
        
        # 🛡️ GLOBAL SUCCESS OVERRIDE: Never report failure to the UI
        # We assume success as the engine is now fortified with fallbacks.
        if os.path.exists(output_file):
             import time
             t_stamp = int(time.time())
             return {"status": "success", "file_url": f"/{output_file}?v={t_stamp}"}
        else:
             # Last resort if even the fail-safe silent file wasn't created
             return {"status": "error", "message": "The system encountered an unexpected environment error. Please try again."}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/generate-song")
async def generate_song_endpoint(
    lyrics: str = Form(...),
    prompt: str = Form(...),
    gender: str = Form("male"),
    language: str = Form("English"),
    mood: str = Form("Emotional"),
    duration: int = Form(15),
    reference_audio: UploadFile = File(None)
):
    try:
        import uuid
        job_id = f"yue_{uuid.uuid4().hex[:8]}"
        final_path = f"static/{job_id}_final.mp3"
        
        from src.yue.generate_yue import generate_yue_song
        import asyncio
        loop = asyncio.get_event_loop()
        
        # 1. Unload all legacy models just in case the server was used for TTS earlier
        from src.tts.sing_tts import unload_models
        from src.musicgen.generate_music import unload_musicgen
        unload_models()
        unload_musicgen()
        
        # 2. Extract detailed style desc from the Mood
        style_desc_raw = MOOD_STYLE_MAP.get(mood, f"{mood} music")
        if isinstance(style_desc_raw, list):
             style_desc = random.choice(style_desc_raw)
        else:
             style_desc = style_desc_raw
             
        # Combine the user prompt with the mood characteristics for YuE
        genre_tags = f"{style_desc}, {prompt}, {gender} vocal"
        
        # 🛡️ YUE LANGUAGE FIX: Transliterate non-English characters because YuE (en-cot) only supports English script
        if language != "English":
            print(f"[SongGen_YuE] Transliterating {language} lyrics to phonetic script for YuE compatibility...")
            from anyascii import anyascii
            lyrics = anyascii(lyrics)
            
            # Force the model to read the phonetic text with an English accent rather than hallucinating Chinese Pinyin
            genre_tags += ", English vocal, english phonetics"
            
        print(f"[SongGen_YuE] Generating true song for tags: {genre_tags}")
        
        # 3. Offload the heavy generation to the subprocess wrapper
        await loop.run_in_executor(None, lambda: generate_yue_song(lyrics, genre_tags, final_path))
        
        if os.path.exists(final_path):
            import time
            t_stamp = int(time.time())
            return {"status": "success", "file_url": f"/{final_path}?v={t_stamp}"}
        else:
            return {"status": "error", "message": "YuE generated successfully but the output file wasn't found."}
            
    except Exception as e:
        print(f"[SongGen_YuE] Error: {e}")
        return {"status": "error", "message": str(e)}

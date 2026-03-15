import json

def save_transcript(transcript: list, filename: str = "transcript.txt"):
    with open(filename, "w", encoding="utf-8") as f:
        for line in transcript:
            f.write(line + "\n")
            
def save_summary(summary: dict, filename: str = "summary.json"):
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

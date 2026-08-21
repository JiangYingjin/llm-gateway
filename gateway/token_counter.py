import json
from starlette.responses import JSONResponse
from google import genai
from .settings import GEMINI_API_KEY
from .messages import build_gemini_contents


async def count_tokens(request):
    if request.method != "POST":
        return JSONResponse({"error": "Only POST requests are supported"}, status_code=405)
    try:
        body = await request.body()
        data = json.loads(body)
        messages = data.get("messages", [])
        model = data.get("model", "gemini-2.5-flash")
        contents = build_gemini_contents(messages)
        client = genai.Client(api_key=GEMINI_API_KEY)
        result = await client.aio.models.count_tokens(model=model, contents=contents)
        return JSONResponse({"total_tokens": result.total_tokens, "model": model})
    except json.JSONDecodeError:
        return JSONResponse({"error": "Invalid JSON"}, status_code=400)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

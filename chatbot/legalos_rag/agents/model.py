"""Make one constrained local-model call and parse its Pydantic result."""

import json

import pydantic


def call(slm, prompt: str, schema: type[pydantic.BaseModel]) -> pydantic.BaseModel:
    """Call Ollama with a JSON schema and return the parsed result.

    Args:
        slm: Configured Ollama model.
        prompt: Complete prompt text.
        schema: Pydantic response schema.

    Returns:
        pydantic.BaseModel: Parsed model response.
    """
    # Ollama only lets the model produce JSON that fits the schema.
    raw = slm.bind(format=schema.model_json_schema()).invoke(prompt).content
    try:
        return schema.model_validate_json(raw)
    except Exception:
        # Read the first JSON object, unwrapping a schema-shaped reply.
        data, _ = json.JSONDecoder().raw_decode(raw[raw.index("{"):])
        return schema.model_validate(data.get("properties", data))

"""Metadados dos motores de voz, disponíveis sem importar bibliotecas de síntese."""


TTS_ENGINES = {
    "xtts": {
        "label": "XTTS-v2",
        "perfil": "Mais rápido em CPU",
        "velocidade_cpu": "Rápido (~3×)",
        "ram_estimada": "~3,5 GB RAM",
        "licenca": "CPML (não comercial)",
        "requires_cpml": True,
        "requires_transcript": False,
        "vantagens": "Geração mais rápida; aceita 1 a 5 WAVs sem transcrição.",
        "desvantagens": "Voz um pouco mais robótica; uso não comercial.",
        "recomendado_para": "Episódios longos ou uso rápido.",
    },
    "qwen3_06b": {
        "label": "Qwen3-TTS 0.6B",
        "perfil": "Voz mais natural e fiel",
        "velocidade_cpu": "Moderado (~7×)",
        "ram_estimada": "~4,5 GB RAM",
        "licenca": "Apache-2.0",
        "requires_cpml": False,
        "requires_transcript": True,
        "vantagens": "Timbre mais fiel; licença livre; libera a RAM ao terminar.",
        "desvantagens": "~2× mais lento em CPU; requer instalação isolada.",
        "recomendado_para": "Máxima fidelidade (1 a 3 WAVs com transcrição automática).",
    },
}


def describe_tts_engine(engine_id: str) -> dict:
    try:
        return TTS_ENGINES[engine_id].copy()
    except (KeyError, TypeError) as exc:
        raise ValueError("Selecione um motor de voz conhecido.") from exc

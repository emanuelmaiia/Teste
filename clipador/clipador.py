#!/usr/bin/env python3
"""Clipador: acha os trechos mais fortes de um vídeo seu e gera cortes verticais (9:16) com logo.

Uso:
  python3 clipador.py VIDEO.mp4 --logo logo.png [--out saida] [--clips 4] [--length 30]
  python3 clipador.py --selftest

Só processa arquivos locais. Não baixa nem busca vídeo nenhum.
Requer ffmpeg/ffprobe no PATH e numpy.
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys

import numpy as np

STEP = 5  # segundos entre candidatos de início


def duracao(video):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(video)],
        capture_output=True, text=True, check=True,
    ).stdout
    return float(json.loads(out)["format"]["duration"])


def energia_audio(video, dur):
    """RMS por segundo do áudio (mono, 16 kHz)."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
         "-f", "s16le", "-"],
        capture_output=True, check=True,
    ).stdout
    amostras = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    por_seg = 16000
    n = int(dur) + 1
    rms = np.zeros(n, dtype=np.float32)
    for s in range(n):
        bloco = amostras[s * por_seg:(s + 1) * por_seg]
        if bloco.size:
            rms[s] = np.sqrt(np.mean(bloco ** 2))
    return rms


def cortes_de_cena(video, limiar=0.35):
    """Segundos em que o vídeo muda de cena."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", str(video), "-vf",
         f"select='gt(scene,{limiar})',showinfo", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    return [float(m) for m in re.findall(r"pts_time:([\d.]+)", proc.stderr)]


def escolher_trechos(pontuacao, dur, length, n):
    """Pega os n melhores inícios (múltiplos de STEP) sem sobreposição."""
    cand = sorted(range(len(pontuacao)), key=lambda i: pontuacao[i], reverse=True)
    escolhidos = []
    for i in cand:
        ini = i * STEP
        if ini + length > dur:
            continue
        if all(abs(ini - e) >= length for e in escolhidos):
            escolhidos.append(ini)
        if len(escolhidos) == n:
            break
    return sorted(escolhidos)


def pontuar(rms, cenas, dur, length):
    """Pontuação de cada início candidato: áudio forte + muitas cenas no trecho."""
    n_cand = int(dur // STEP) + 1
    pont = np.zeros(n_cand, dtype=np.float32)
    rms_norm = rms / (rms.max() or 1.0)
    cenas = np.asarray(cenas, dtype=np.float32)
    for i in range(n_cand):
        ini = i * STEP
        fim = min(ini + length, len(rms_norm))
        if ini >= fim:
            continue
        audio = float(rms_norm[ini:fim].mean())
        movimento = float(np.sum((cenas >= ini) & (cenas < ini + length))) if cenas.size else 0.0
        pont[i] = audio + 0.1 * movimento
    return pont


def gerar_corte(video, logo, ini, length, saida):
    filtro = (
        "[0:v]crop=ih*9/16:ih,scale=1080:1920,setsar=1[v];"
        "[1:v]scale=240:-1[l];"
        "[v][l]overlay=W-w-48:48[out]"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", str(ini), "-i", str(video), "-i", str(logo),
         "-t", str(length), "-filter_complex", filtro, "-map", "[out]", "-map", "0:a?",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
         "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(saida)],
        check=True,
    )


def main():
    ap = argparse.ArgumentParser(description="Gera cortes verticais dos melhores trechos de um vídeo seu.")
    ap.add_argument("video", nargs="?", help="vídeo de origem (arquivo local seu)")
    ap.add_argument("--logo", help="imagem da logo (PNG com transparência)")
    ap.add_argument("--out", default="cortes", help="pasta de saída")
    ap.add_argument("--clips", type=int, default=4, help="quantos cortes gerar")
    ap.add_argument("--length", type=int, default=30, help="duração de cada corte, em segundos")
    ap.add_argument("--selftest", action="store_true", help="roda os testes internos e sai")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if not args.video or not args.logo:
        ap.error("informe VIDEO e --logo")

    video = pathlib.Path(args.video)
    logo = pathlib.Path(args.logo)
    saida = pathlib.Path(args.out)
    saida.mkdir(parents=True, exist_ok=True)

    dur = duracao(video)
    print(f"Vídeo: {dur:.0f}s. Analisando áudio e cenas...")
    rms = energia_audio(video, dur)
    cenas = cortes_de_cena(video)
    pont = pontuar(rms, cenas, dur, args.length)
    trechos = escolher_trechos(pont, dur, args.length, args.clips)
    if not trechos:
        sys.exit("Nenhum trecho cabe na duração pedida. Tente --length menor.")

    for k, ini in enumerate(trechos, 1):
        arq = saida / f"corte_{k:02d}_{ini}s.mp4"
        print(f"Gerando {arq} (de {ini}s, {args.length}s)")
        gerar_corte(video, logo, ini, args.length, arq)
    print(f"Pronto: {len(trechos)} cortes em {saida.resolve()}")


def selftest():
    # Trecho com áudio alto e muitas cenas deve ser escolhido.
    dur = 120.0
    rms = np.full(121, 0.05, dtype=np.float32)
    rms[60:90] = 0.9  # pico de áudio entre 60s e 90s
    pont = pontuar(rms, [62, 65, 70, 75], dur, 30)
    assert int(np.argmax(pont)) * STEP in range(55, 65), pont
    # Os trechos escolhidos não se sobrepõem e cabem na duração.
    trechos = escolher_trechos(pont, dur, 30, 3)
    assert len(trechos) >= 1
    for a, b in zip(trechos, trechos[1:]):
        assert b - a >= 30
    assert all(t + 30 <= dur for t in trechos)
    print("selftest ok")


if __name__ == "__main__":
    main()

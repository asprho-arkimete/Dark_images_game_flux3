# Dark_images_game_flux3

Gioco dark horror in cui lo scopo è massacrare le vittime. Crea sfondi e inserisci i personaggi che preferisci nelle location horror.

> **Avviso:** il progetto contiene contenuti violenti ed espliciti, ed è destinato esclusivamente a un pubblico adulto (18+). Usalo solo con personaggi di fantasia.

## Come si gioca

- Sono già incluse 3 location di base: il portico per l'impiccagione, il letto antico per il bondage e la vasca da bagno per il soffocamento.
- Seleziona le armi nel riquadro in basso a destra e infliggi le ferite cliccando sui personaggi con le armi.
- **FLUX 3** rende poi le ferite realistiche. In alternativa è supportato anche **FLUX 2**, con molte LoRA.
- Sono presenti due link ad **A2e** per Image to Video e Video to Video, per animare le immagini create.
- Una sezione di editing manuale (scala, riempimento, timbro clone) permette di aumentare la quantità di sangue e di ferite.
- **SAM 3** seleziona le zone dell'immagine tramite un prompt a tua scelta, così puoi modificarle indipendentemente dal resto dell'immagine.
- In alcuni momenti il gioco ti chiederà di premere una lettera insieme al click per proseguire.

### Funzioni extra

- Estrazione dei fotogrammi da un video.
- **Daz 3D**: crea manichini e modelli 3D per gestire le pose dei personaggi nell'immagine.

## Installazione

1. Installa Anaconda: <https://www.anaconda.com/download>
2. Installa Python 3.10: <https://www.python.org/downloads/release/python-3100/>
3. Installa Cursor: <https://cursor.com/download>
4. Apri Anaconda ed esegui i comandi seguenti:

```bash
# Clona il progetto
git clone https://github.com/asprho-arkimete/Dark_images_game_flux3.git
cd Dark_images_game_flux3

# Crea l'ambiente virtuale
python -m venv vdark

# Attiva l'ambiente (Windows)
vdark\Scripts\activate

# Installa PyTorch con CUDA
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu132

# Installa i requisiti
pip install -r requirements.txt
```

## Download dei modelli

1. Scarica le LoRA da <https://huggingface.co/Asprho/megalora/tree/main> e metti le LoRA di FLUX 2 nella cartella `loraflux2`.
2. Scarica altre LoRA per FLUX 2 e FLUX 3 da CivitAI: <https://civitai.red/>
3. Metti le LoRA di FLUX 3 nella cartella `loraflux3`.
4. Crea la cartella `output`.

## Avvio

Avvia il gioco:

```bash
python dark_images.py
```

Altri script:

| Script | Funzione |
| --- | --- |
| `wan2.py` | Image to Video (Wan) |
| `v2v.py` | Video to Video (Wan) |
| `flux3.py` | Solo generazione con FLUX 3 |
| `<python prova.py` | Conversione delle LoRA |



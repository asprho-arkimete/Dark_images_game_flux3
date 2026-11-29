Dark_images_game_flux3, un gioco dark horror dove lo scopo è massacrare le vittime, crea sfondi e metti i personaggi che preferisci nelle location horror, ci sono gia di base 3 locations: 
(portico per impiccata, letto antico per il Bondage, e vasca da bagno per il soffocamento); seleziona le armi nella riquattro  in basso a destra e infliggi le ferite, fliccando sui personaggi con le armi.
flux 3 poi rendera le ferite realistiche, in alternativa c'è anche il supporto a flux 2 con molte lora; in oltre ci sono due link ad A2e per Image to video e Video to video, per animare le imagini crealizzate;
in oltre c'è anche una sezione di edit manuale (scala,riempimento, timbro clone) per espandere la quandita di sangue e ferite.
Sam 3 si occupera di selezionale le zone del immagine tramite un prompt a vostra scelta e farle modificare indipendentemente dal immagine.
Alcune volte, il gioco per proseguire vi chiedera di premere una lettera insieme al click.
funzioni extra:
estrai fotogrammi da video,
Daz 3d crea manichini /modelli 3d per gestire le posa dei personaggi nel image.

istalla Anaconda: https://www.anaconda.com/download
ISTALLA python 3.10: https://www.python.org/downloads/release/python-3100/
istalla: cursor: https://cursor.com/download
Apri Anaconda e:
{ 
Copia il progetto: git clone: https://github.com/asprho-arkimete/Dark_images_game_flux3.git
crea amb venv: python -m venv vdark
attiva amb: cd vdark//scripts//activate
istalla cuda: pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu132
istalla requisiti: pip install -r requirements.txt
}

scarica: https://huggingface.co/Asprho/megalora/tree/main
Metti i lora flux 2 nella cartella: loraflux2

scarica altri lora flux 2 e flux 3 da civitai: https://civitai.red/

metti i lora di flux 3 nella cartella: loraflux3

crea cartella: output

avvia gioco: python dark_images.py
altri script: wan{wan2.py, v2v.py}
only flux 3: {python flux3.py}
converti lora: {python.py}



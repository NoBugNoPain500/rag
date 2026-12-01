import os, re, unicodedata
import py_vncorenlp

_SEG = None
def get_segmenter(save_dir):
    global _SEG
    if _SEG is None:
        save_dir = os.path.abspath(save_dir)
        if not (os.path.exists(os.path.join(save_dir, 'VnCoreNLP-1.2.jar')) and os.path.isdir(os.path.join(save_dir, 'models'))):
            os.makedirs(save_dir, exist_ok=True)
            py_vncorenlp.download_model(save_dir=save_dir)
        cwd = os.getcwd()
        try: _SEG = py_vncorenlp.VnCoreNLP(annotators=['wseg'], save_dir=save_dir)
        finally: os.chdir(cwd)
    return _SEG
def normalize(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', str(text))).strip()
def segment(text, save_dir):
    return ' '.join(get_segmenter(save_dir).word_segment(normalize(text)))

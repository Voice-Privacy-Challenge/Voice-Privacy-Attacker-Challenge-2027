try:
    from . import torchaudio_compat  # speechbrain 1.0 still calls torchaudio.list_audio_backends
except Exception:
    pass

from .data_io import read_kaldi_format, save_kaldi_format, parse_yaml, save_yaml, write_table, load_wav_from_scp
from .path_management import create_clean_dir, remove_contents_in_dir, get_datasets, scan_checkpoint, copy_data_dir
from .logger import setup_logger

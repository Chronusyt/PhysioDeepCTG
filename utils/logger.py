import logging
import os


def setup_logging(log_dir: str, name: str = "train") -> logging.Logger:
	"""Setup logging to file and console."""
	os.makedirs(log_dir, exist_ok=True)

	logger = logging.getLogger(name)
	logger.setLevel(logging.INFO)

	# Clear existing handlers to avoid duplicate logs
	logger.handlers = []

	file_handler = logging.FileHandler(os.path.join(log_dir, f"{name}.log"))
	file_handler.setLevel(logging.INFO)

	console_handler = logging.StreamHandler()
	console_handler.setLevel(logging.INFO)

	formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
	file_handler.setFormatter(formatter)
	console_handler.setFormatter(formatter)

	logger.addHandler(file_handler)
	logger.addHandler(console_handler)
	return logger


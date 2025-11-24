import telebot, threading, logging, time, os
from queue import Queue
from config import Config

log = logging.getLogger("Telegram")
queue = Queue()
bot = None

def queue_alert(img_path):
    queue.put(img_path)

def _worker():
    global bot
    if not Config.TELEGRAM_TOKEN or not Config.TELEGRAM_CHAT_ID:
        log.warning("Telegram no configurado.")
        return
    bot = telebot.TeleBot(Config.TELEGRAM_TOKEN)
    while True:
        try:
            path = queue.get()
            if os.path.exists(path):
                with open(path, "rb") as img:
                    bot.send_photo(Config.TELEGRAM_CHAT_ID, img, caption="🚨 Intruso detectado por SecureNet")
        except Exception as e:
            log.error(e)
        time.sleep(1)

def init_bot_thread():
    threading.Thread(target=_worker, daemon=True).start()

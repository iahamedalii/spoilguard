import logging
import json
import time
import sys
from flask import request, g


class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra_fields"):
            payload.update(record.extra_fields)
        return json.dumps(payload)


def configure_logging(app):
    logger = logging.getLogger("coldchain")
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.handlers = [handler]
    logger.propagate = False

    @app.before_request
    def _start_timer():
        g._request_start = time.time()

    @app.after_request
    def _log_request(response):
        duration_ms = round((time.time() - g.get("_request_start", time.time())) * 1000, 2)
        logger.info(
            "request",
            extra={"extra_fields": {
                "method": request.method, "path": request.path,
                "status": response.status_code, "duration_ms": duration_ms,
                "remote_addr": request.remote_addr,
            }},
        )
        return response

    return logger

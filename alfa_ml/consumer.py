"""Потребитель RabbitMQ.

news.collected → разбор новости → news.article.processed (новость, шаблоны с таблицами, предложения с ID).
company.ai-preparation.requested → карточки под компанию и роль → company.ai-preparation.completed.

Доставка at least once (README News-Collector-Service): дубли отсекаются по event_id.
"""
import asyncio
import json
import logging
import uuid
from functools import partial

import aio_pika

from alfa_ml import config, service, store
from alfa_ml.contracts import AiPreparationRequested, NewsCollected

log = logging.getLogger("alfa_ml.consumer")


async def run():
    while True:   # обрыв сети или перезапуск RabbitMQ — ждём и подключаемся снова
        try:
            conn = await aio_pika.connect_robust(config.RABBITMQ_URL)
            async with conn:
                ch = await conn.channel()
                await ch.set_qos(prefetch_count=1)
                news_x = await ch.declare_exchange(config.RABBITMQ_EXCHANGE, aio_pika.ExchangeType.TOPIC, durable=True)
                prep_x = await ch.declare_exchange(config.RABBITMQ_PREP_EXCHANGE, aio_pika.ExchangeType.TOPIC, durable=True)
                for x, q, key in ((news_x, config.RABBITMQ_OUT_QUEUE, config.RABBITMQ_OUT_KEY),
                                  (prep_x, config.RABBITMQ_PREP_OUT_QUEUE, config.RABBITMQ_PREP_OUT_KEY)):
                    await (await ch.declare_queue(q, durable=True)).bind(x, routing_key=key)
                in_news = await ch.declare_queue(config.RABBITMQ_IN_QUEUE, passive=True)   # очередь объявляет News-Collector
                in_prep = await ch.declare_queue(config.RABBITMQ_PREP_QUEUE, durable=True)  # свою очередь объявляем сами
                await in_prep.bind(prep_x, routing_key=config.RABBITMQ_PREP_KEY)
                await in_news.consume(partial(_news, exchange=news_x))
                await in_prep.consume(partial(_prep, exchange=prep_x))
                log.info("слушаю %s и %s", config.RABBITMQ_IN_QUEUE, config.RABBITMQ_PREP_QUEUE)
                await asyncio.Future()
        except Exception as e:
            log.error("RabbitMQ: %s: %s — повтор через 10 с", type(e).__name__, e)
            await asyncio.sleep(10)


async def _publish(exchange, key: str, body: dict, message_id: str, kind: str):
    await exchange.publish(aio_pika.Message(json.dumps(body, ensure_ascii=False, default=str).encode(),
                                            content_type="application/json", delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                                            message_id=message_id, type=kind), routing_key=key)


async def _news(msg: aio_pika.IncomingMessage, exchange):
    async with msg.process(requeue=False):     # сбой обработки не зацикливает очередь: фиксируем ошибку и идём дальше
        try:
            ev = NewsCollected(**json.loads(msg.body))
        except Exception as e:
            log.error("битое сообщение %s: %s", msg.message_id, e)
            return
        if store.seen(ev.event_id):
            return
        try:
            res = await asyncio.to_thread(service.handle_news, ev.news, ev.event_id)
            store.mark(ev.event_id, ev.news.id, "done")
            a = store.article(ev.news.id)
            body = {"event_id": ev.event_id, "event_type": "news.article.processed", "version": 1,
                    "article": json.loads(a.model_dump_json()) if a else None, "cards": res.get("cards", [])}
            await _publish(exchange, config.RABBITMQ_OUT_KEY, body, ev.event_id, "news.article.processed")
            log.info("обработано %s: важность %s, шаблоны %s", ev.news.title[:60], res.get("importance"), res.get("templates"))
        except Exception as e:
            store.mark(ev.event_id, ev.news.id, "error", str(e)[:500])
            log.exception("ошибка обработки %s", ev.event_id)


async def _prep(msg: aio_pika.IncomingMessage, exchange):
    async with msg.process(requeue=False):
        try:
            ev = AiPreparationRequested(**json.loads(msg.body))
        except Exception as e:
            log.error("битый запрос карточек %s: %s", msg.message_id, e)
            return
        if store.seen(ev.event_id):
            return
        try:
            body = await asyncio.to_thread(service.prepare, ev)
            store.mark(ev.event_id, ev.company_id, "done")
            log.info("запрос %s: компания %s, роль %s, карточек %s", ev.request_id, ev.company_id, ev.role, len(body["cards"]))
        except Exception as e:
            store.mark(ev.event_id, ev.company_id, "error", str(e)[:500])
            log.exception("ошибка запроса карточек %s", ev.request_id)
            body = {"event_type": "company.ai-preparation.completed", "version": 1, "request_id": ev.request_id,
                    "company_id": ev.company_id, "cards": [], "reason": f"ошибка: {type(e).__name__}"}
        await _publish(exchange, config.RABBITMQ_PREP_OUT_KEY, {"event_id": str(uuid.uuid4()), "causation_id": ev.event_id, **body}, ev.request_id,
                       "company.ai-preparation.completed")

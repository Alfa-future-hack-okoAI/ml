"""Потребитель RabbitMQ: news.collected → разбор и карточки → news.article.processed.

Доставка at least once (README News-Collector-Service): дубли отсекаются по event_id.
"""
import asyncio
import json
import logging

import aio_pika

from alfa_ml import config, service, store
from alfa_ml.contracts import NewsCollected

log = logging.getLogger("alfa_ml.consumer")


async def run():
    while True:   # обрыв сети или перезапуск RabbitMQ — ждём и подключаемся снова
        try:
            conn = await aio_pika.connect_robust(config.RABBITMQ_URL)
            async with conn:
                ch = await conn.channel()
                await ch.set_qos(prefetch_count=1)
                exchange = await ch.declare_exchange(config.RABBITMQ_EXCHANGE, aio_pika.ExchangeType.TOPIC, durable=True)
                out_q = await ch.declare_queue(config.RABBITMQ_OUT_QUEUE, durable=True)
                await out_q.bind(exchange, routing_key=config.RABBITMQ_OUT_KEY)
                in_q = await ch.declare_queue(config.RABBITMQ_IN_QUEUE, passive=True)   # очередь объявляет News-Collector
                log.info("слушаю %s", config.RABBITMQ_IN_QUEUE)
                async with in_q.iterator() as it:
                    async for msg in it:
                        await _handle(msg, exchange)
        except Exception as e:
            log.error("RabbitMQ: %s: %s — повтор через 10 с", type(e).__name__, e)
            await asyncio.sleep(10)


async def _handle(msg: aio_pika.IncomingMessage, exchange):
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
                    "article": json.loads(a.model_dump_json(exclude={"sentences"})) if a else None, "cards": res.get("cards", [])}
            await exchange.publish(aio_pika.Message(json.dumps(body, ensure_ascii=False).encode(), content_type="application/json",
                                                    delivery_mode=aio_pika.DeliveryMode.PERSISTENT, message_id=ev.event_id,
                                                    type="news.article.processed"), routing_key=config.RABBITMQ_OUT_KEY)
            log.info("обработано %s: важность %s, карточек %s", ev.news.title[:60], res.get("importance"), len(res.get("cards", [])))
        except Exception as e:
            store.mark(ev.event_id, ev.news.id, "error", str(e)[:500])
            log.exception("ошибка обработки %s", ev.event_id)

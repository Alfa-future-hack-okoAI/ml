"""Потребители RabbitMQ — два независимых брокера, у каждого своё соединение и свой цикл переподключения.

News-Collector (vhost news): news.collected → разбор новости → news.article.processed.
Account-Service (vhost account): company.ai-preparation.requested.v1 → результат у ML → completed.v1 / failed.v1.
Контракт Account-Service: README_RABBITMQ.md, contracts/company.ai-preparation.finished.v1.schema.json.

Доставка at least once: новость с тем же event_id не разбирается повторно; повтор запроса подготовки получает
тот же ответ (тот же event_id). ACK — только после сохранения результата и подтверждённой публикации ответа.
"""
import asyncio
import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial

import aio_pika
from pamqp.commands import Basic

from alfa_ml import config, intake, service, store
from alfa_ml.contracts import AiPreparationRequested, NewsCollected

log = logging.getLogger("alfa_ml.consumer")
NEWS_MAX_ATTEMPTS, NEWS_RETRY_DELAY_S = 5, 10   # устойчивая ошибка (битые данные) не крутится в очереди бесконечно


async def run():
    if not config.ACCOUNT_RABBITMQ_ENABLED:
        await _loop("news", _news_topology)
        return
    concurrency = config.ACCOUNT_DAILY_CONCURRENCY
    daily_executor = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="daily-cards")
    try:
        await asyncio.gather(
            _loop("news", _news_topology),
            _loop("account", _account_topology),
            _loop("account-daily", partial(_daily_account_topology, executor=daily_executor),
                  prefetch_count=concurrency),
        )
    finally:
        daily_executor.shutdown(wait=False, cancel_futures=True)


async def _loop(name: str, setup, *, prefetch_count: int = 1):
    url = config.RABBITMQ_URL if name == "news" else config.ACCOUNT_RABBITMQ_URL
    while True:   # обрыв сети или перезапуск брокера — ждём и подключаемся снова; второй брокер при этом работает
        try:
            conn = await aio_pika.connect_robust(url)
            async with conn:
                ch = await conn.channel(publisher_confirms=True, on_return_raises=name == "news")
                await ch.set_qos(prefetch_count=prefetch_count)
                await setup(ch)
                await asyncio.Future()
        except Exception as e:
            log.error("RabbitMQ %s: %s: %s — повтор через 10 с", name, type(e).__name__, e)
            await asyncio.sleep(10)


# ── News-Collector ──────────────────────────────────────────────────────────
async def _news_topology(ch):
    x = await ch.declare_exchange(config.RABBITMQ_EXCHANGE, aio_pika.ExchangeType.TOPIC, durable=True)
    await (await ch.declare_queue(config.RABBITMQ_OUT_QUEUE, durable=True)).bind(x, routing_key=config.RABBITMQ_OUT_KEY)
    q = await ch.declare_queue(config.RABBITMQ_IN_QUEUE, passive=True)   # очередь объявляет News-Collector
    await q.consume(partial(_news, exchange=x))
    log.info("слушаю %s", config.RABBITMQ_IN_QUEUE)


async def _news(msg: aio_pika.IncomingMessage, exchange):
    async with msg.process(requeue=True, ignore_processed=True):
        try:
            ev = NewsCollected(**json.loads(msg.body))
        except Exception as e:                 # битое сообщение не теряется молча: оно в events со статусом rejected
            mid = msg.message_id or "sha256:" + hashlib.sha256(msg.body).hexdigest()[:32]
            store.mark(mid, None, "rejected", f"битое сообщение: {type(e).__name__}: {str(e)[:300]}")
            log.error("битое сообщение %s: %s", mid, e)
            return
        if store.seen(ev.event_id):
            return
        news, reasons = intake.check_news(ev.news)
        reasons = intake.check_event(ev.event_type, ev.version) + reasons
        if reasons:
            store.mark(ev.event_id, ev.news.id, "rejected", "; ".join(reasons))
            log.warning("новость %s отклонена: %s", ev.news.id, "; ".join(reasons))
            return
        pending = store.pending_news_publication(ev.event_id)
        if pending is None:
            try:
                old = store.article(news.id)
                # Повтор статьи с новым event_id не требует повторного разбора моделью.
                duplicate = old is not None and old.parsed_by == "llm"
                res = {} if duplicate else await asyncio.to_thread(service.handle_news, news, ev.event_id)
                article = store.article(news.id)
                story = await asyncio.to_thread(service.story_of, article) if article else None
                body = json.dumps({"event_id": ev.event_id, "event_type": "news.article.processed", "version": 1,
                                   "article": article.model_dump(mode="json") if article else None, "story": story,
                                   "cards": res.get("cards", [])}, ensure_ascii=False)
            except Exception as e:
                # Сбой может быть временным (база, сеть): сообщение возвращается в очередь. ACK без результата
                # терял новость — брокер её больше не доставлял, BI не получал news.article.processed.
                attempt = store.news_attempt(ev.event_id)
                if attempt < NEWS_MAX_ATTEMPTS:
                    store.mark(ev.event_id, ev.news.id, "error_retry", f"попытка {attempt}: {str(e)[:480]}")
                    log.exception("ошибка обработки %s, попытка %s — повтор", ev.event_id, attempt)
                    await asyncio.sleep(NEWS_RETRY_DELAY_S)
                    await msg.nack(requeue=True)
                    return
                store.mark(ev.event_id, ev.news.id, "error", f"после {attempt} попыток: {str(e)[:480]}")
                log.exception("ошибка обработки %s после %s попыток — новость пропущена", ev.event_id, attempt)
                return
            status = "duplicate" if duplicate else "done"
            store.save_news_publication(ev.event_id, body, status)
        else:
            body, status = pending

        try:
            confirmation = await exchange.publish(aio_pika.Message(
                body.encode(), content_type="application/json", delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                message_id=ev.event_id, type="news.article.processed", app_id="ml-service",
            ), routing_key=config.RABBITMQ_OUT_KEY, mandatory=True)
            if not isinstance(confirmation, Basic.Ack):
                raise RuntimeError("RabbitMQ не подтвердил публикацию обработанной новости")
        except Exception as e:
            store.mark(ev.event_id, news.id, "publish_retry", str(e)[:500])
            log.warning("ответ по новости %s не опубликован: %s — повтор", ev.event_id, e)
            await asyncio.sleep(5)
            await msg.nack(requeue=True)
            return

        store.finish_news_publication(ev.event_id, news.id, status)
        log.info("результат обработки новости %s опубликован: %s", news.id, status)


# ── Account-Service ─────────────────────────────────────────────────────────
async def _account_topology(ch):
    """Те же имена и аргументы, что объявляет Account (broker/topology.py): иначе RabbitMQ вернёт PRECONDITION_FAILED."""
    dlx = await ch.declare_exchange(config.ACCOUNT_DLX, aio_pika.ExchangeType.TOPIC, durable=True)
    failed = await ch.declare_queue(config.ACCOUNT_DLX, durable=True, arguments={"x-queue-type": "quorum"})
    await failed.bind(dlx, routing_key="#")
    x = await ch.declare_exchange(config.ACCOUNT_EXCHANGE, aio_pika.ExchangeType.DIRECT, durable=True)
    args = {"x-queue-type": "quorum", "x-dead-letter-exchange": config.ACCOUNT_DLX, "x-delivery-limit": 20}
    requests = await ch.declare_queue(config.ACCOUNT_REQUESTS_QUEUE, durable=True, arguments=args)
    results = await ch.declare_queue(config.ACCOUNT_RESULTS_QUEUE, durable=True, arguments=args)
    await requests.bind(x, routing_key=config.ACCOUNT_KEY_REQUESTED)
    await results.bind(x, routing_key=config.ACCOUNT_KEY_COMPLETED)
    await results.bind(x, routing_key=config.ACCOUNT_KEY_FAILED)
    await requests.consume(partial(_prep, exchange=x))
    log.info("слушаю %s", config.ACCOUNT_REQUESTS_QUEUE)


async def _daily_account_topology(ch, *, executor: ThreadPoolExecutor):
    await ch.declare_exchange(config.ACCOUNT_DLX, aio_pika.ExchangeType.TOPIC, durable=True)
    daily = await ch.declare_exchange(config.ACCOUNT_DAILY_EXCHANGE, aio_pika.ExchangeType.DIRECT, durable=True)
    results = await ch.declare_exchange(config.ACCOUNT_EXCHANGE, aio_pika.ExchangeType.DIRECT, durable=True)
    requests = await ch.declare_queue(config.ACCOUNT_DAILY_QUEUE, durable=True, arguments={
        "x-queue-type": "quorum", "x-dead-letter-exchange": config.ACCOUNT_DLX, "x-delivery-limit": 20,
    })
    await requests.bind(daily, routing_key=config.ACCOUNT_KEY_REQUESTED)
    await requests.consume(partial(_prep, exchange=results, executor=executor))
    log.info("слушаю %s", config.ACCOUNT_DAILY_QUEUE)


async def _prep(msg: aio_pika.IncomingMessage, exchange, executor: ThreadPoolExecutor | None = None):
    try:
        ev = AiPreparationRequested(**json.loads(msg.body))
    except Exception as e:
        log.error("битый запрос подготовки %s: %s — в DLQ", msg.message_id, e)
        await msg.reject(requeue=False)
        return
    try:
        body, _ = await asyncio.get_running_loop().run_in_executor(executor, service.prepare, ev)
    except Exception as e:
        log.exception("ошибка подготовки %s", ev.request_id)
        body = service._finished(ev, error={"code": "ML_INTERNAL_ERROR", "message": f"{type(e).__name__}: {str(e)[:300]}",
                                            "retryable": True})
        store.save_response(ev.request_id, body)
        body = store.response(ev.request_id)
    kind = "completed" if body["event_type"].endswith("completed") else "failed"
    try:
        await exchange.publish(aio_pika.Message(
            json.dumps(body, ensure_ascii=False).encode(), content_type="application/json", content_encoding="utf-8",
            delivery_mode=aio_pika.DeliveryMode.PERSISTENT, message_id=body["event_id"], correlation_id=ev.request_id,
            type=f"CompanyAiPreparation{kind.capitalize()}", app_id="ml-service",
            timestamp=datetime.fromisoformat(body["occurred_at"])),
            routing_key=config.ACCOUNT_KEY_COMPLETED if kind == "completed" else config.ACCOUNT_KEY_FAILED, mandatory=True)
    except Exception as e:                      # ответ не ушёл — запрос вернётся в очередь (повтор получит тот же ответ)
        log.error("ответ на %s не опубликован: %s — повтор", ev.request_id, e)
        await msg.nack(requeue=True)
        return
    await msg.ack()
    log.info("запрос %s: компания %s, роль %s → %s %s", ev.request_id, ev.company_id, ev.role, kind,
             (body.get("result") or body.get("error") or {}).get("result_id") or (body.get("error") or {}).get("code"))

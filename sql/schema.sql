-- Run this once in the Supabase SQL Editor.
-- The tables live in their own schema, which Supabase's public web API does not expose.
create schema if not exists zaytoona;

create table if not exists zaytoona.chats (
  id          text primary key,
  state       jsonb not null,
  busy_until  timestamptz not null default '-infinity',  -- one reply at a time per chat
  updated_at  timestamptz not null default now()
);

create table if not exists zaytoona.bookings (
  code        text primary key,
  chat_id     text not null unique references zaytoona.chats (id) on delete cascade,  -- one trial per chat
  class_id    text not null,
  first_name  text not null,
  created_at  timestamptz not null default now()
);
create index if not exists bookings_class on zaytoona.bookings (class_id);

create table if not exists zaytoona.usage (
  key         text primary key,
  count       integer not null,
  expires_at  timestamptz not null
);

-- Extra protection in case the schema is ever exposed: no policies means no access through the web API.
alter table zaytoona.chats enable row level security;
alter table zaytoona.bookings enable row level security;
alter table zaytoona.usage enable row level security;

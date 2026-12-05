#!/usr/bin/env node
"use strict";

const { spawn } = require("node:child_process");
const { join } = require("node:path");

const child = spawn("bash", [join(__dirname, "..", "quickstart.sh"), ...process.argv.slice(2)], {
  stdio: "inherit",
});
child.on("error", (error) => {
  console.error(`Phosphor could not start setup: ${error.message}`);
  process.exitCode = 1;
});
const handlers = new Map();
for (const signal of ["SIGINT", "SIGTERM", "SIGHUP"]) {
  const relay = () => child.kill(signal);
  handlers.set(signal, relay);
  process.on(signal, relay);
}
child.on("exit", (code, signal) => {
  for (const [name, relay] of handlers) process.removeListener(name, relay);
  if (signal) process.kill(process.pid, signal);
  else process.exitCode = code;
});

#!/bin/bash
# firefly: the Aider harness's toolchains under bench-tools (as on mo, x86-64 builds), the venv, the npm packages
set -e
T=/usr3/local/src/momoe/bench-tools
cd $T
cat > env.sh <<EOF
# the Aider polyglot harness on firefly: every toolchain and cache under $T
export T=$T
export GOROOT=\$T/go GOPATH=\$T/gopath GOCACHE=\$T/gocache GOMODCACHE=\$T/gopath/pkg/mod
export RUSTUP_HOME=\$T/rustup CARGO_HOME=\$T/cargo
export JAVA_HOME=\$T/jdk GRADLE_USER_HOME=\$T/gradle
export npm_config_cache=\$T/npm-cache
export PATH=\$T/go/bin:\$T/node/bin:\$T/jdk/bin:\$T/cargo/bin:\$T/venv/bin:\$PATH
EOF
. ./env.sh
[ -x go/bin/go ] || curl -sSL https://go.dev/dl/go1.23.4.linux-amd64.tar.gz | tar xz
[ -x node/bin/node ] || { mkdir -p node && curl -sSL https://nodejs.org/dist/v22.11.0/node-v22.11.0-linux-x64.tar.xz | tar xJ --strip-components=1 -C node; }
[ -x jdk/bin/java ] || { mkdir -p jdk && curl -sSL "https://api.adoptium.net/v3/binary/latest/21/ga/linux/x64/jdk/hotspot/normal/eclipse" | tar xz --strip-components=1 -C jdk; }
[ -x cargo/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal > /tmp/rustup-firefly.log 2>&1
[ -x venv/bin/python ] || python3 -m venv venv
venv/bin/pip -q install -e ./aider pytest lox pandas matplotlib typer imgcat > /tmp/aider-pip-firefly.log 2>&1
mkdir -p npm-install && cd npm-install && { [ -f package.json ] || npm init -y > /dev/null; } && npm install -s jest@29.7.0 @babel/core@7.25.2 @exercism/babel-preset-javascript@0.2.1 @exercism/eslint-config-javascript@0.6.0 @types/jest@29.5.12 @types/node@20.12.12 babel-jest@29.6.4 core-js@3.37.1 eslint@8.49.0 > /tmp/npm-firefly.log 2>&1
cd $T
go version; node --version; java -version 2>&1 | head -1; cargo --version; aider --version 2>&1 | tail -1; pytest --version
grep '"version"' npm-install/node_modules/jest/package.json
for t in g++ cmake make python3; do printf "%s: %s\n" $t "$(command -v $t || echo MISSING)"; done
echo TOOLCHAINS-DONE

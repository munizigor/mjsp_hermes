#!/bin/bash

network_name="hermes-network"

# 1. Check if the network exists; create with a compatible subnet if it does not
if ! sudo docker network inspect $network_name >/dev/null 2>&1; then
    echo "Network '$network_name' not found. Creating it..."
    sudo docker network create --subnet=172.20.0.0/16 $network_name
fi

cd whisper/whisper_cpp_cuda && sudo docker compose up
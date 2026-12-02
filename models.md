# Models used in the experiments

Ollama version: ollama version is 0.40.19

## gemma3-27b-16k:latest
```
  Model
    architecture        gemma3         
    parameters          27.0B          
    context length      131072         
    embedding length    5376           
    quantization        Q4_K_M         
    template source     go_template    

  Capabilities
    completion    

  Parameters
    num_ctx    16384              
    stop       "<end_of_turn>"    

--- FROM line and parameters of the Modelfile:
FROM ~/.ollama/models/blobs/sha256-4e83142e3ad3719ac61334f70a956dcc60bbba8adb29de5114161310bb9f7170
PARAMETER num_ctx 16384
PARAMETER stop <end_of_turn>
```
## qwen2.5-coder-32b-16k:latest
```
  Model
    architecture        qwen2                 
    parameters          32.8B                 
    context length      32768                 
    embedding length    5120                  
    quantization        Q4_K_M                
    template source     gguf_chat_template    

  Capabilities
    tools         
    completion    

  Parameters
    num_ctx    16384    

--- FROM line and parameters of the Modelfile:
FROM ~/.ollama/models/blobs/sha256-8e2fd78ff55e7cdf577fda257bac2776feb7d73d922613caf35468073807e815
PARAMETER num_ctx 16384
```
## qwen2.5-32b-16k:latest
```
  Model
    architecture        qwen2                 
    parameters          32.8B                 
    context length      32768                 
    embedding length    5120                  
    quantization        Q4_K_M                
    template source     gguf_chat_template    

  Capabilities
    tools         
    completion    

  Parameters
    num_ctx    16384    

--- FROM line and parameters of the Modelfile:
FROM ~/.ollama/models/blobs/sha256-2e5f6daea180dbc59f65a40641e94d3973b5dbaa32b3c0acf54647fa874e519e
PARAMETER num_ctx 16384
```
## llama3.1-8b-16k:latest
```
  Model
    architecture        llama                 
    parameters          8.0B                  
    context length      131072                
    embedding length    4096                  
    quantization        Q4_K_M                
    template source     gguf_chat_template    

  Capabilities
    tools         
    completion    

  Parameters
    stop       "<|start_header_id|>"    
    stop       "<|end_header_id|>"      
    stop       "<|eot_id|>"             
    num_ctx    16384                    

--- FROM line and parameters of the Modelfile:
FROM ~/.ollama/models/blobs/sha256-7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c
PARAMETER num_ctx 16384
PARAMETER stop <|start_header_id|>
PARAMETER stop <|end_header_id|>
PARAMETER stop <|eot_id|>
```

## GGUF files (sha256)
```
4e83142e3ad3719ac61334f70a956dcc60bbba8adb29de5114161310bb9f7170  google_gemma-3-27b-it-Q4_K_M.gguf
```

## gemma3-27b-16k chat template
```
{{- range $i, $_ := .Messages }}
{{- $last := eq (len (slice $.Messages $i)) 1 }}
{{- if eq .Role "user" }}<start_of_turn>user
{{- if and (eq $i 1) $.System }}
{{ $.System }}
{{ end }}
{{ .Content }}<end_of_turn>
{{ else if eq .Role "assistant" }}<start_of_turn>model
{{ .Content }}<end_of_turn>
{{ end }}
{{- if $last }}<start_of_turn>model
{{ end }}
{{- end }}
```

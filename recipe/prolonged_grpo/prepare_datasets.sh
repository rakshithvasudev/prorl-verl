#!/usr/bin/env bash
set -euo pipefail

# ProRL Dataset Preparation Script
# Prepares all 5 domains (136K total examples) for ProRL training

# Configuration
DATA_DIR=${DATA_DIR:-"${HOME}/data/prorl"}
HDFS_DIR=${HDFS_DIR:-""}
DATASETS=${DATASETS:-"all"}  # Options: math,code,stem,logic,instruct,all
LOG_FILE="${DATA_DIR}/dataset_preparation.log"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Helper functions
log() {
    echo -e "${GREEN}[$(date '+%Y-%m-%d %H:%M:%S')]${NC} $1" | tee -a "${LOG_FILE}"
}

warn() {
    echo -e "${YELLOW}[WARNING]${NC} $1" | tee -a "${LOG_FILE}"
}

error() {
    echo -e "${RED}[ERROR]${NC} $1" | tee -a "${LOG_FILE}"
}

info() {
    echo -e "${BLUE}[INFO]${NC} $1" | tee -a "${LOG_FILE}"
}

# Print banner
print_banner() {
    echo -e "${BLUE}"
    echo "=============================================="
    echo "    ProRL Dataset Preparation Script"
    echo "=============================================="
    echo -e "${NC}"
    echo "📊 Preparing datasets for ProRL training"
    echo "🎯 Target: 136K examples across 5 domains"
    echo ""
    echo "Configuration:"
    echo "  📁 Data Directory: ${DATA_DIR}"
    echo "  🌐 HDFS Directory: ${HDFS_DIR:-"Not configured"}"
    echo "  📋 Datasets: ${DATASETS}"
    echo "  📝 Log File: ${LOG_FILE}"
    echo ""
}

# Check dependencies
check_dependencies() {
    log "Checking dependencies..."
    
    # Check Python packages
    python3 -c "import datasets, pandas, numpy, tqdm" 2>/dev/null || {
        error "Missing required Python packages. Please install:"
        error "pip install datasets pandas numpy tqdm huggingface_hub"
        exit 1
    }
    
    # Check verl installation
    python3 -c "from verl.utils.hdfs_io import copy, makedirs" 2>/dev/null || {
        error "verl package not found. Please install verl first."
        exit 1
    }
    
    log "✅ All dependencies satisfied"
}

# Create directories
setup_directories() {
    log "Setting up directories..."
    
    mkdir -p "${DATA_DIR}"
    mkdir -p "$(dirname "${LOG_FILE}")"
    
    log "✅ Directories created"
}

# Run dataset preparation
prepare_datasets() {
    log "Starting dataset preparation..."
    
    # Build command
    local cmd="python3 -m verl.recipe.prolonged_grpo.data_prep.prepare_prorl_datasets"
    cmd+=" --output_dir ${DATA_DIR}"
    
    if [[ -n "${HDFS_DIR}" ]]; then
        cmd+=" --hdfs_dir ${HDFS_DIR}"
    fi
    
    if [[ "${DATASETS}" != "all" ]]; then
        cmd+=" --datasets ${DATASETS}"
    fi
    
    info "Executing: ${cmd}"
    
    # Run with error handling
    if eval "${cmd}" 2>&1 | tee -a "${LOG_FILE}"; then
        log "✅ Dataset preparation completed successfully"
    else
        error "❌ Dataset preparation failed"
        exit 1
    fi
}

# Verify output
verify_output() {
    log "Verifying dataset output..."
    
    local domains=("math" "code" "stem" "logic" "instruct")
    local total_files=0
    local total_size=0
    
    for domain in "${domains[@]}"; do
        local domain_dir="${DATA_DIR}/${domain}"
        
        if [[ -d "${domain_dir}" ]]; then
            local file_count=$(find "${domain_dir}" -name "*.parquet" | wc -l)
            local domain_size=$(du -sh "${domain_dir}" | cut -f1)
            
            info "📁 ${domain}: ${file_count} files, ${domain_size}"
            total_files=$((total_files + file_count))
        else
            warn "Missing domain directory: ${domain_dir}"
        fi
    done
    
    total_size=$(du -sh "${DATA_DIR}" | cut -f1)
    
    log "📊 Total: ${total_files} files, ${total_size}"
    
    # Check minimum expected files (2 per domain: train + validation)
    if [[ ${total_files} -lt 10 ]]; then
        warn "Expected at least 10 files (2 per domain), found ${total_files}"
        warn "Some datasets may have failed to prepare"
    fi
}

# Print usage instructions
print_usage() {
    log "Dataset preparation completed! 🎉"
    echo ""
    echo -e "${GREEN}Next steps:${NC}"
    echo "1. Update your config file with the data paths:"
    echo "   train_files: ["
    echo "     \"${DATA_DIR}/math/deepscaler-40k.parquet\","
    echo "     \"${DATA_DIR}/code/eurus-24k.parquet\","
    echo "     \"${DATA_DIR}/stem/scp-25k.parquet\","
    echo "     \"${DATA_DIR}/logic/reasoning-gym-37k.parquet\","
    echo "     \"${DATA_DIR}/instruct/llama-nemotron-10k.parquet\""
    echo "   ]"
    echo ""
    echo "2. Start ProRL training:"
    echo "   cd verl/recipe/prolonged_grpo"
    echo "   bash run_prolonged_grpo_qwen_1.5b.sh"
    echo ""
    echo "📝 Full preparation log: ${LOG_FILE}"
}

# Main execution
main() {
    print_banner
    check_dependencies
    setup_directories
    prepare_datasets
    verify_output
    print_usage
}

# Handle script arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --data-dir)
            DATA_DIR="$2"
            shift 2
            ;;
        --hdfs-dir)
            HDFS_DIR="$2"
            shift 2
            ;;
        --datasets)
            DATASETS="$2"
            shift 2
            ;;
        --help|-h)
            echo "ProRL Dataset Preparation Script"
            echo ""
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --data-dir DIR     Local data directory (default: ~/data/prorl)"
            echo "  --hdfs-dir DIR     HDFS directory for backup (optional)"
            echo "  --datasets LIST    Comma-separated list: math,code,stem,logic,instruct,all (default: all)"
            echo "  --help, -h         Show this help message"
            echo ""
            echo "Environment Variables:"
            echo "  DATA_DIR          Override default data directory"
            echo "  HDFS_DIR          Override default HDFS directory"
            echo "  DATASETS          Override default datasets to prepare"
            echo ""
            echo "Examples:"
            echo "  $0                                    # Prepare all datasets"
            echo "  $0 --datasets math,code               # Prepare only math and code"
            echo "  $0 --data-dir /tmp/prorl              # Use custom data directory"
            echo "  $0 --hdfs-dir /user/data/prorl        # Enable HDFS backup"
            exit 0
            ;;
        *)
            error "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Run main function
main 
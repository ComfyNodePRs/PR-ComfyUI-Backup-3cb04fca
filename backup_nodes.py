import os
import folder_paths
from pathlib import Path
from typing import List, Tuple
import json


class HuggingFaceBackup:
    """Backup all models to HuggingFace Hub"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "repo_id": ("STRING", {
                    "default": "username/comfyui-models-backup",
                    "multiline": False
                }),
                "private_repo": ("BOOLEAN", {"default": True}),
                "skip_existing": ("BOOLEAN", {"default": True}),
                "remove_difference": ("BOOLEAN", {"default": False}),
                "num_workers": ("INT", {
                    "default": 4,
                    "min": 1,
                    "max": 16,
                    "step": 1
                }),
            },
            "optional": {
                "token": ("STRING", {
                    "default": "",
                    "multiline": False
                }),
            },
        }
    
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "backup_models"
    CATEGORY = "backup"
    OUTPUT_NODE = True

    def backup_models(self, repo_id: str, private_repo: bool, skip_existing: bool, remove_difference: bool, num_workers: int, token: str = ""):
        try:
            from huggingface_hub import HfApi, create_repo
        except ImportError:
            return ("ERROR: Please install huggingface_hub: pip install huggingface_hub",)
        
        # Get token from parameter or environment
        if not token:
            token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        if not token:
            return ("ERROR: Please provide token or set HF_TOKEN environment variable",)
        
        try:
            from huggingface_hub import upload_large_folder
            
            api = HfApi(token=token)
            
            # Create repo if it doesn't exist
            try:
                create_repo(repo_id, token=token, private=private_repo, exist_ok=True)
            except Exception as e:
                print(f"Repo creation note: {e}")
            
            # Get models directory
            models_path = folder_paths.models_dir
            
            if not os.path.exists(models_path):
                return ("ERROR: Models directory not found",)
            
            # Count files and size
            print(f"\nScanning models directory: {models_path}")
            file_count = 0
            total_size = 0
            for root, dirs, files in os.walk(models_path):
                for file in files:
                    if not file.startswith('.'):
                        file_count += 1
                        total_size += os.path.getsize(os.path.join(root, file))
            
            if file_count == 0:
                return ("No files found to upload",)
            
            print(f"Uploading {file_count} files ({total_size / 1024 / 1024 / 1024:.2f} GB)...")
            print(f"Using {num_workers} workers")
            
            try:
                # Upload entire models folder at once
                api.upload_large_folder(
                    folder_path=models_path,
                    repo_id=repo_id,
                    repo_type="model",
                    ignore_patterns=[".*"],  # Ignore hidden files
                    num_workers=num_workers,
                )
                
                status_msg = f"SUCCESS: Uploaded {file_count} files ({total_size / 1024 / 1024 / 1024:.2f} GB) to {repo_id}"
                print(status_msg)
                
                # Remove remote files not found locally if enabled
                if remove_difference:
                    print("\nChecking for remote files to remove...")
                    try:
                        # Get list of files in remote repo
                        remote_files = set(api.list_repo_files(repo_id, repo_type="model", token=token))
                        
                        # Get list of local files (relative to models_path)
                        local_files = set()
                        for root, dirs, files in os.walk(models_path):
                            for file in files:
                                if not file.startswith('.'):
                                    rel_path = os.path.relpath(os.path.join(root, file), models_path)
                                    # Convert Windows paths to forward slashes for HF
                                    rel_path = rel_path.replace(os.sep, '/')
                                    local_files.add(rel_path)
                        
                        # Find files to delete (in remote but not local)
                        files_to_delete = remote_files - local_files
                        
                        if files_to_delete:
                            print(f"Removing {len(files_to_delete)} files from remote that don't exist locally...")
                            for file_path in files_to_delete:
                                try:
                                    api.delete_file(path_in_repo=file_path, repo_id=repo_id, repo_type="model", token=token)
                                    print(f"  Deleted: {file_path}")
                                except Exception as e:
                                    print(f"  Failed to delete {file_path}: {e}")
                            status_msg += f" | Removed {len(files_to_delete)} remote files"
                        else:
                            print("No remote files to remove")
                    except Exception as e:
                        print(f"Warning: Failed to remove remote differences: {e}")
                
                return (status_msg,)
            except Exception as e:
                error_msg = f"ERROR: Upload failed - {str(e)}"
                print(error_msg)
                return (error_msg,)
            
        except Exception as e:
            error_msg = f"ERROR: {str(e)}"
            print(error_msg)
            return (error_msg,)
    
    def _get_all_model_folders(self) -> List[Tuple[str, str]]:
        """Get all model folders in the models directory"""
        base_path = folder_paths.models_dir
        folders = []
        
        # Get all subdirectories in models folder
        if os.path.exists(base_path):
            for item in os.listdir(base_path):
                item_path = os.path.join(base_path, item)
                if os.path.isdir(item_path):
                    folders.append((item, item_path))
        
        return folders


class HuggingFaceRestore:
    """Restore all models from HuggingFace Hub"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "repo_id": ("STRING", {
                    "default": "username/comfyui-models-backup",
                    "multiline": False
                }),
                "skip_existing": ("BOOLEAN", {"default": True}),
                "remove_difference": ("BOOLEAN", {"default": False}),
                "num_workers": ("INT", {
                    "default": 4,
                    "min": 1,
                    "max": 16,
                    "step": 1
                }),
            },
            "optional": {
                "token": ("STRING", {
                    "default": "",
                    "multiline": False
                }),
            },
        }
    
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "restore_models"
    CATEGORY = "backup"
    OUTPUT_NODE = True

    def restore_models(self, repo_id: str, skip_existing: bool, remove_difference: bool, num_workers: int, token: str = ""):
        try:
            from huggingface_hub import snapshot_download, HfApi
        except ImportError:
            return ("ERROR: Please install huggingface_hub: pip install huggingface_hub",)
        
        # Get token from parameter or environment
        if not token:
            token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        if not token:
            return ("ERROR: Please provide token or set HF_TOKEN environment variable",)
        
        try:
            base_path = folder_paths.models_dir
            
            print(f"\nDownloading repository {repo_id}...")
            print(f"Using {num_workers} parallel downloads")
            print(f"Skip existing files: {skip_existing}")
            
            # Use native snapshot_download with parallel support
            downloaded_path = snapshot_download(
                repo_id=repo_id,
                token=token,
                local_dir=base_path,
                local_dir_use_symlinks=False,
                max_workers=num_workers,  # Native parallel downloads
                ignore_patterns=[".*"],  # Ignore hidden files
            )
            
            # Count downloaded files and size
            downloaded_files = 0
            total_size = 0
            for root, dirs, files in os.walk(downloaded_path):
                for file in files:
                    if not file.startswith('.'):
                        downloaded_files += 1
                        total_size += os.path.getsize(os.path.join(root, file))
            
            status_msg = f"SUCCESS: Downloaded {downloaded_files} files ({total_size / 1024 / 1024 / 1024:.2f} GB) from {repo_id}"
            print(status_msg)
            
            # Remove local files not found in remote if enabled
            if remove_difference:
                print("\nChecking for local files to remove...")
                try:
                    # Get list of files in remote repo
                    api = HfApi()
                    remote_files = set(api.list_repo_files(repo_id, repo_type="model", token=token))
                    
                    # Get list of local files (relative to base_path)
                    files_to_delete = []
                    for root, dirs, files in os.walk(base_path):
                        for file in files:
                            if not file.startswith('.'):
                                file_path = os.path.join(root, file)
                                rel_path = os.path.relpath(file_path, base_path)
                                # Convert Windows paths to forward slashes for comparison
                                rel_path_normalized = rel_path.replace(os.sep, '/')
                                
                                if rel_path_normalized not in remote_files:
                                    files_to_delete.append(file_path)
                    
                    if files_to_delete:
                        print(f"Removing {len(files_to_delete)} local files that don't exist in remote...")
                        for file_path in files_to_delete:
                            try:
                                os.remove(file_path)
                                print(f"  Deleted: {file_path}")
                            except Exception as e:
                                print(f"  Failed to delete {file_path}: {e}")
                        
                        # Remove empty directories
                        for root, dirs, files in os.walk(base_path, topdown=False):
                            for dir_name in dirs:
                                dir_path = os.path.join(root, dir_name)
                                try:
                                    if not os.listdir(dir_path):  # If directory is empty
                                        os.rmdir(dir_path)
                                        print(f"  Removed empty directory: {dir_path}")
                                except Exception as e:
                                    pass  # Ignore errors for non-empty dirs
                        
                        status_msg += f" | Removed {len(files_to_delete)} local files"
                    else:
                        print("No local files to remove")
                except Exception as e:
                    print(f"Warning: Failed to remove local differences: {e}")
            
            return (status_msg,)
            
        except Exception as e:
            error_msg = f"ERROR: {str(e)}"
            print(error_msg)
            return (error_msg,)


class HuggingFaceListModels:
    """List models available in HuggingFace backup repo"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "repo_id": ("STRING", {
                    "default": "username/comfyui-models-backup",
                    "multiline": False
                }),
            },
            "optional": {
                "token": ("STRING", {
                    "default": "",
                    "multiline": False
                }),
            },
        }
    
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("model_list",)
    FUNCTION = "list_models"
    CATEGORY = "backup"
    OUTPUT_NODE = True

    def list_models(self, repo_id: str, token: str = ""):
        try:
            from huggingface_hub import HfApi
        except ImportError:
            return ("ERROR: Please install huggingface_hub: pip install huggingface_hub",)
        
        # Get token from parameter or environment
        if not token:
            token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        if not token:
            return ("ERROR: Please provide token or set HF_TOKEN environment variable",)
        
        try:
            api = HfApi()
            repo_files = api.list_repo_files(repo_id, token=token)
            
            # Organize by model type
            models_by_type = {}
            for file in repo_files:
                if '/' in file:
                    model_type = file.split('/')[0]
                    if model_type not in models_by_type:
                        models_by_type[model_type] = []
                    models_by_type[model_type].append(file)
            
            # Format output
            output = [f"Models in {repo_id}:\n"]
            for model_type, files in sorted(models_by_type.items()):
                output.append(f"\n{model_type} ({len(files)} files):")
                for file in sorted(files)[:10]:  # Show first 10
                    output.append(f"  - {file}")
                if len(files) > 10:
                    output.append(f"  ... and {len(files) - 10} more")
            
            result = "\n".join(output)
            print(result)
            return (result,)
            
        except Exception as e:
            error_msg = f"ERROR: {str(e)}"
            print(error_msg)
            return (error_msg,)


NODE_CLASS_MAPPINGS = {
    "HuggingFaceBackup": HuggingFaceBackup,
    "HuggingFaceRestore": HuggingFaceRestore,
    "HuggingFaceListModels": HuggingFaceListModels,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HuggingFaceBackup": "HF Backup Models",
    "HuggingFaceRestore": "HF Restore Models",
    "HuggingFaceListModels": "HF List Models",
}

"""Command-line interface for Grimoire Retriever."""

import argparse
import sys
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown

from grimoire_retriever.config import settings
from grimoire_retriever.ingest import LoreIngester
from grimoire_retriever.retriever import LoreRetriever


console = Console()


def ingest_command(args: argparse.Namespace) -> int:
    """Handle the ingest command."""
    source_path = Path(args.path)
    
    if not source_path.exists():
        console.print(f"[red]Error:[/red] Path '{source_path}' does not exist.")
        return 1
    
    console.print(f"[blue]Ingesting lore from:[/blue] {source_path}")
    
    try:
        ingester = LoreIngester(
            collection_name=args.collection or settings.COLLECTION_NAME,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
        
        if source_path.is_file():
            if not source_path.suffix.lower() == '.md':
                console.print("[yellow]Warning:[/yellow] File is not a markdown file.")
            stats = ingester.ingest_file(source_path)
        else:
            stats = ingester.ingest_directory(source_path, recursive=args.recursive)
        
        console.print(Panel(
            f"[green]Ingestion complete![/green]\n\n"
            f"Files processed: {stats.get('files_processed', 1)}\n"
            f"Chunks created: {stats.get('chunks_created', 0)}\n"
            f"Collection: {args.collection or settings.COLLECTION_NAME}",
            title="Summary"
        ))
        return 0
        
    except Exception as e:
        console.print(f"[red]Error during ingestion:[/red] {e}")
        return 1


def query_command(args: argparse.Namespace) -> int:
    """Handle the query command."""
    query = " ".join(args.query)
    
    if not query.strip():
        console.print("[red]Error:[/red] Please provide a query.")
        return 1
    
    console.print(f"[blue]Searching for:[/blue] {query}\n")
    
    try:
        retriever = LoreRetriever(
            collection_name=args.collection or settings.COLLECTION_NAME
        )
        
        results = retriever.query(
            query_text=query,
            n_results=args.num_results,
            include_distances=True,
        )
        
        if not results.results:
            console.print("[yellow]No results found.[/yellow]")
            return 0
        
        for i, result in enumerate(results.results, 1):
            source_info = f"[dim]{result.source}[/dim]" if result.source else ""
            distance_info = f"[dim](similarity: {1 - result.distance:.2%})[/dim]" if result.distance else ""
            
            console.print(Panel(
                Markdown(result.content),
                title=f"Result {i} {source_info} {distance_info}",
                border_style="green" if i == 1 else "blue"
            ))
        
        return 0
        
    except Exception as e:
        console.print(f"[red]Error during query:[/red] {e}")
        return 1


def list_command(args: argparse.Namespace) -> int:
    """Handle the list command to show collection info."""
    try:
        retriever = LoreRetriever(
            collection_name=args.collection or settings.COLLECTION_NAME
        )
        
        info = retriever.get_collection_info()
        
        table = Table(title="Collection Information")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")
        
        table.add_row("Collection Name", info.get("name", "N/A"))
        table.add_row("Document Count", str(info.get("count", 0)))
        table.add_row("Embedding Model", settings.EMBEDDING_MODEL)
        
        console.print(table)
        return 0
        
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        return 1


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="grimoire",
        description="A RAG-powered lore notes search utility for fantasy world-building content.",
    )
    
    parser.add_argument(
        "--version",
        action="version",
        version="%(prog)s 0.1.0"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Ingest command
    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Ingest markdown lore files into the database"
    )
    ingest_parser.add_argument(
        "path",
        type=str,
        help="Path to markdown file or directory"
    )
    ingest_parser.add_argument(
        "-c", "--collection",
        type=str,
        help="Collection name (default: from config)"
    )
    ingest_parser.add_argument(
        "-r", "--recursive",
        action="store_true",
        help="Recursively process directories"
    )
    ingest_parser.add_argument(
        "--chunk-size",
        type=int,
        default=settings.CHUNK_SIZE,
        help=f"Chunk size for text splitting (default: {settings.CHUNK_SIZE})"
    )
    ingest_parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=settings.CHUNK_OVERLAP,
        help=f"Chunk overlap for text splitting (default: {settings.CHUNK_OVERLAP})"
    )
    ingest_parser.set_defaults(func=ingest_command)
    
    # Query command
    query_parser = subparsers.add_parser(
        "query",
        help="Query the lore database"
    )
    query_parser.add_argument(
        "query",
        nargs="+",
        help="Natural language query"
    )
    query_parser.add_argument(
        "-n", "--num-results",
        type=int,
        default=5,
        help="Number of results to return (default: 5)"
    )
    query_parser.add_argument(
        "-c", "--collection",
        type=str,
        help="Collection name (default: from config)"
    )
    query_parser.set_defaults(func=query_command)
    
    # List command
    list_parser = subparsers.add_parser(
        "list",
        help="List collection information"
    )
    list_parser.add_argument(
        "-c", "--collection",
        type=str,
        help="Collection name (default: from config)"
    )
    list_parser.set_defaults(func=list_command)
    
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """Main entry point for the CLI."""
    parser = create_parser()
    args = parser.parse_args(argv)
    
    if args.command is None:
        parser.print_help()
        return 0
    
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

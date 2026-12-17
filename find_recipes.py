"""CLI-интерфейс Recipe Finder: связывает поиск, ИИ и экспорт в PDF."""
import random

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from ai_assistant import (
    MODEL_NAME,
    ai_generate_recipe,
    ollama_set_keep_alive,
    ollama_status,
    parse_ai_recipe,
)
from pdf_export import export_pdf
from search_engine import load_data, search

console = Console()


def print_results(results):
    if not results:
        console.print("[yellow]Ничего не нашлось. Попробуйте другие ингредиенты.[/yellow]\n")
        return

    table = Table(title="🍳 Что можно приготовить", show_lines=True, header_style="bold cyan")
    table.add_column("#", style="dim", width=3)
    table.add_column("Рецепт", style="bold green")
    table.add_column("Совпадение", justify="right", style="magenta")
    table.add_column("Ингредиенты", style="white")

    for i, (rec, score) in enumerate(results, 1):
        ings = rec["ingredients"]
        if len(ings) > 80:
            ings = ings[:77] + "..."
        table.add_row(str(i), escape(rec["title"]), f"{score:.0%}", escape(ings))

    console.print(table)
    console.print("[dim]Подсказка: введите [yellow]pdf <номер>[/yellow], чтобы сохранить рецепт в PDF.[/dim]\n")


def main():
    recipes, vectorizer, matrix, vocab = load_data()
    ai_enabled = False
    last_results = []

    def header():
        console.print(Panel.fit(
            f"[bold green]Recipe Finder[/bold green]\n"
            f"В базе: [cyan]{len(recipes)}[/cyan] рецептов.\n"
            f"ИИ ({MODEL_NAME}): см. статус по команде [yellow]ai status[/yellow]\n"
            f"[yellow]ai on[/yellow] / [yellow]ai off[/yellow] / [yellow]ai status[/yellow] — управление ИИ\n"
            f"[yellow]gen <продукты>[/yellow] — ИИ придумает подробный рецепт\n"
            f"[yellow]pdf <номер>[/yellow] — сохранить рецепт в красивый PDF\n"
            f"[yellow]r[/yellow] — случайный рецепт, [yellow]q[/yellow] — выход",
            border_style="cyan",
        ))

    header()

    while True:
        try:
            query = Prompt.ask("\n[bold cyan]Ваши ингредиенты / команда[/bold cyan]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]До встречи![/dim]")
            break

        if not query:
            continue

        low = query.lower()
        if low in ("q", "quit", "exit", "выход"):
            console.print("[dim]До встречи![/dim]")
            break

        if low in ("ai on", "ии вкл"):
            ok, err = ollama_set_keep_alive(-1)
            if ok:
                ai_enabled = True
                console.print("[bold green]ИИ включён и загружен в VRAM.[/bold green]")
            else:
                console.print(f"[red]Не удалось включить ИИ: {err}[/red]")
            continue

        if low in ("ai off", "ии выкл"):
            ok, err = ollama_set_keep_alive(0)
            if ok:
                ai_enabled = False
                console.print("[bold yellow]ИИ выгружен из VRAM.[/bold yellow]")
            else:
                console.print(f"[red]Ошибка выгрузки: {err}[/red]")
            continue

        if low in ("ai status", "ии статус"):
            _, msg = ollama_status()
            console.print(f"[cyan]Статус ИИ:[/cyan] {msg}")
            continue

        if low.startswith(("gen ", "ии ")):
            ing = query[4:] if low.startswith("gen ") else query[3:]
            if not ing.strip():
                console.print("[yellow]Укажите продукты: gen яйца сыр макароны[/yellow]")
                continue
            console.print("[dim]ИИ придумывает подробный рецепт...[/dim]")
            text, err = ai_generate_recipe(ing.strip(), keep_loaded=ai_enabled)
            if err:
                console.print(f"[red]Ошибка ИИ: {err}[/red]")
            else:
                parsed = parse_ai_recipe(text, ing.strip())
                console.print(Panel(
                    escape(text),
                    title=f"🤖 {parsed['title']}",
                    border_style="magenta",
                ))
                last_results = [(parsed, 1.0)] + last_results
                console.print("[dim]Подсказка: введите [yellow]pdf 1[/yellow], чтобы сохранить этот рецепт в PDF.[/dim]")
            continue

        if low.startswith("pdf "):
            parts = query.split()
            if len(parts) < 2 or not parts[1].isdigit():
                console.print("[yellow]Использование: pdf 1[/yellow]")
                continue
            num = int(parts[1])
            if not last_results or num < 1 or num > len(last_results):
                console.print("[yellow]Такого номера нет. Сначала найдите рецепты.[/yellow]")
                continue
            try:
                out_path = export_pdf(last_results[num - 1][0])
                console.print(f"[bold green]PDF сохранён:[/bold green] {out_path.resolve()}")
            except Exception as e:
                console.print(f"[red]Ошибка PDF: {e}[/red]")
            continue

        if low in ("r", "random", "рандом"):
            rec = random.choice(recipes)
            console.print(Panel(
                f"[bold green]{escape(rec['title'])}[/bold green]\n"
                f"[bold]Ингредиенты:[/bold] {escape(rec['ingredients'])}\n"
                + (f"[bold]Ссылка:[/bold] {rec['url']}\n" if rec.get("url") else "")
                + (f"[bold]Картинка:[/bold] {rec['image']}" if rec.get("image") else ""),
                title="🎲 Случайный рецепт",
                border_style="yellow",
            ))
            continue

        last_results = search(recipes, vectorizer, matrix, vocab, query)
        print_results(last_results)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        console.print("\n[dim]Выход по Ctrl+C. До встречи![/dim]")
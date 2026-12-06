# Step 2 of 2: builds the .pptx from deck_spec.json by driving PowerPoint (COM).
#   powershell -File docs\slides\build_deck.ps1
param(
    [string]$Spec = "docs\slides\deck_spec.json",
    [string]$Out = "docs\slides\GoalDream_presentation.pptx",
    [string]$PngDir = "docs\slides\preview"
)
$ErrorActionPreference = "Stop"
$root = (Get-Location).Path
$Spec = Join-Path $root $Spec; $Out = Join-Path $root $Out; $PngDir = Join-Path $root $PngDir
New-Item -ItemType Directory -Force $PngDir | Out-Null
$data = Get-Content $Spec -Raw -Encoding UTF8 | ConvertFrom-Json

function C([string]$hex) {
    $r = [Convert]::ToInt32($hex.Substring(0, 2), 16); $g = [Convert]::ToInt32($hex.Substring(2, 2), 16); $b = [Convert]::ToInt32($hex.Substring(4, 2), 16)
    return [int]($r + 256 * $g + 65536 * $b)
}
function P([double]$inches) { return [single]($inches * 72) }

function Set-Paras($shape, $paras, [int]$align, [int]$anchor, [bool]$bullet, [double]$gap) {
    $tf = $shape.TextFrame
    $tf.WordWrap = -1
    $tf.AutoSize = 0
    $tf.VerticalAnchor = $anchor
    $tr = $tf.TextRange
    $tr.Text = ""
    $first = $true
    foreach ($p in @($paras)) {
        if (-not $first) { [void]$tr.InsertAfter("`r") }
        $first = $false
        foreach ($run in @($p)) {
            $t = [string]$run.t
            if ($t.Length -eq 0) { continue }
            $r = $tr.InsertAfter($t)
            $r.Font.Name = [string]$run.font
            $r.Font.Size = [single]$run.size
            $r.Font.Bold = $(if ($run.bold) { -1 } else { 0 })
            $r.Font.Italic = $(if ($run.italic) { -1 } else { 0 })
            $r.Font.Color.RGB = (C ([string]$run.color))
        }
    }
    $tr.ParagraphFormat.Alignment = $align
    if ($bullet) {
        $tr.ParagraphFormat.Bullet.Visible = -1
        $tr.ParagraphFormat.Bullet.Character = 8226
        $tr.ParagraphFormat.LineRuleAfter = 0
        $tr.ParagraphFormat.SpaceAfter = [single]$gap
        $tf.Ruler.Levels(1).FirstMargin = 0
        $tf.Ruler.Levels(1).LeftMargin = 18
    }
}

$app = New-Object -ComObject PowerPoint.Application
$pres = $app.Presentations.Add(0)
$pres.PageSetup.SlideWidth = 960
$pres.PageSetup.SlideHeight = 540
$idx = 0
foreach ($sd in @($data.slides)) {
    $idx++
    $sl = $pres.Slides.Add($idx, 12)   # ppLayoutBlank
    $sl.FollowMasterBackground = 0
    $sl.Background.Fill.Solid()
    $sl.Background.Fill.ForeColor.RGB = (C ([string]$sd.bg))
    foreach ($op in @($sd.ops)) {
        switch ($op.k) {
            "text" {
                $sh = $sl.Shapes.AddTextbox(1, (P $op.x), (P $op.y), (P $op.w), (P $op.h))
                $sh.Name = [string]$op.name
                $tf = $sh.TextFrame
                $tf.MarginLeft = 0; $tf.MarginRight = 0; $tf.MarginTop = 0; $tf.MarginBottom = 0
                $bul = $false; $gp = 0
                if ($op.bullet) { $bul = $true; $gp = [double]$op.gap }
                Set-Paras $sh $op.paras ([int]$op.align) ([int]$op.anchor) $bul $gp
                $sh.Height = (P $op.h)
            }
            "shape" {
                $type = switch ([string]$op.shape) { "oval" { 9 } "rect" { 1 } default { 5 } }
                $sh = $sl.Shapes.AddShape($type, (P $op.x), (P $op.y), (P $op.w), (P $op.h))
                $sh.Name = [string]$op.name
                $sh.Shadow.Visible = 0
                $sh.Fill.Solid()
                $sh.Fill.ForeColor.RGB = (C ([string]$op.fill))
                if ($op.line) { $sh.Line.ForeColor.RGB = (C ([string]$op.line)); $sh.Line.Weight = 1.25 } else { $sh.Line.Visible = 0 }
                if ($type -eq 5) { $sh.Adjustments.Item(1) = [single]$op.radius }
                $tf = $sh.TextFrame
                $tf.MarginLeft = 6; $tf.MarginRight = 6; $tf.MarginTop = 3; $tf.MarginBottom = 3
                if (@($op.paras).Count -gt 0) { Set-Paras $sh $op.paras ([int]$op.align) 3 $false 0 }
            }
            "line" {
                $ln = $sl.Shapes.AddLine((P $op.x1), (P $op.y1), (P $op.x2), (P $op.y2))
                $ln.Line.ForeColor.RGB = (C ([string]$op.color))
                $ln.Line.Weight = [single]$op.width
                $ln.Line.EndArrowheadStyle = 2
                if ($op.both) { $ln.Line.BeginArrowheadStyle = 2 }
                if ($op.dash) { $ln.Line.DashStyle = 4 }
            }
            "pic" {
                $pc = $sl.Shapes.AddPicture([string]$op.path, 0, -1, (P $op.x), (P $op.y), -1, -1)
                $pc.LockAspectRatio = -1
                if ($op.w) { $pc.Width = (P $op.w) } elseif ($op.h) { $pc.Height = (P $op.h) }
                $pc.Left = (P $op.x); $pc.Top = (P $op.y)
            }
            "table" {
                $rows = @($op.rows); $nr = $rows.Count; $nc = @($rows[0]).Count
                $ts = $sl.Shapes.AddTable($nr, $nc, (P $op.x), (P $op.y), (P $op.w), (P $op.h))
                $tbl = $ts.Table
                $fills = @($op.fills); $cw = @($op.colw)
                for ($c = 1; $c -le $nc; $c++) { $tbl.Columns($c).Width = (P $cw[$c - 1]) }
                for ($r = 1; $r -le $nr; $r++) {
                    for ($c = 1; $c -le $nc; $c++) {
                        $cell = $tbl.Cell($r, $c)
                        $cell.Shape.Fill.Solid()
                        $cell.Shape.Fill.ForeColor.RGB = (C ([string]$fills[$r - 1]))
                        $trg = $cell.Shape.TextFrame.TextRange
                        $trg.Text = [string]@($rows[$r - 1])[$c - 1]
                        $trg.Font.Name = "Calibri"; $trg.Font.Size = [single]$op.size
                        $trg.Font.Bold = $(if ($r -eq 1) { -1 } else { 0 })
                        $trg.Font.Color.RGB = $(if ($r -eq 1) { (C "FFFFFF") } else { (C "1B2A41") })
                    }
                }
            }
        }
    }
    if ($sd.notes) { $sl.NotesPage.Shapes.Placeholders(2).TextFrame.TextRange.Text = [string]$sd.notes }
}
$pres.SaveAs($Out, 24)
for ($i = 1; $i -le $pres.Slides.Count; $i++) {
    try { $pres.Slides($i).Export((Join-Path $PngDir ("slide{0:D2}.png" -f $i)), "PNG", 1600, 900) }
    catch { Write-Output "export failed for slide $i : $($_.Exception.Message)" }
}
$pres.Close()
$app.Quit()
Write-Output "saved $Out"

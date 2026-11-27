# Publish the first release. Later versions are published by the v* tag workflow.
[CmdletBinding()]
param(
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9-]*/[a-zA-Z0-9_.-]+$')]
    [string]$Repository = 'LeeSH825/attitudesim4NN',
    [string]$ModelsFrom,
    [string]$GhPath = 'gh',
    [string]$GitPath = 'git',
    [string]$PythonPath
)

$ErrorActionPreference = 'Stop'
$tag = 'v1.0.0'
$project = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$dist = Join-Path $project 'dist'
$gh = (Get-Command $GhPath -CommandType Application -ErrorAction Stop).Source
if ($GitPath -eq 'git' -and -not (Get-Command git -ErrorAction SilentlyContinue)) {
    $GitPath = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/native/git/cmd/git.exe'
}
$git = (Get-Command $GitPath -CommandType Application -ErrorAction Stop).Source
if (-not $PythonPath) {
    $PythonPath = Join-Path $project '.venv/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $PythonPath)) { $PythonPath = 'python' }
}
$python = (Get-Command $PythonPath -CommandType Application -ErrorAction Stop).Source

function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$([IO.Path]::GetFileName($Program)) exited with status $LASTEXITCODE." }
}

function Invoke-RepoGit([string[]]$Arguments) {
    # Use the same account for the API and for git's HTTPS credential helper.
    Invoke-Checked $git (@('-c', 'credential.helper=', '-c', 'credential.helper=!gh auth git-credential') + $Arguments)
}

function Get-Release {
    $raw = & $gh release view $tag -R $Repository --json 'isDraft,isPrerelease,assets,url' 2>$null
    if ($LASTEXITCODE -eq 0) { return $raw | ConvertFrom-Json }
}

function Get-AssetMatch($Release, [string]$Name) {
    $remote = @($Release.assets | Where-Object { $_.name -ceq $Name })
    if ($remote.Count -eq 0) { return $false }
    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $dist $Name)).Hash.ToLowerInvariant()
    if ($remote.Count -ne 1 -or $remote[0].state -ne 'uploaded' -or $remote[0].digest -cne "sha256:$hash") {
        throw "Release asset $Name already exists with different contents or state."
    }
    return $true
}

$previousPath = $env:PATH
$previousPrompt = $env:GIT_TERMINAL_PROMPT
$env:PATH = (Split-Path $gh) + [IO.Path]::PathSeparator + $env:PATH
$env:GIT_TERMINAL_PROMPT = '0'
try {
    $repo = Invoke-Checked $gh @('api', "repos/$Repository") | ConvertFrom-Json
    if ($repo.full_name -ine $Repository -or -not $repo.permissions.push -or $repo.archived) {
        throw "This GitHub account needs write access to the active repository $Repository."
    }
    $account = Invoke-Checked $gh @('api', 'user') | ConvertFrom-Json
    $branch = $repo.default_branch
    $work = Join-Path $dist ('publish-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $work -Force | Out-Null
    $clone = Join-Path $work 'checkout'
    Invoke-RepoGit @('-c', "init.defaultBranch=$branch", 'clone', '--no-tags', '--single-branch', "https://github.com/$Repository.git", $clone)
    $build = @((Join-Path $PSScriptRoot 'build_release.py'), '--repo', $Repository, '--tag', $tag,
               '--stage-source', $clone, '--output', $dist)
    if (-not $ModelsFrom) {
        $portable = Join-Path $project 'my_filter_portable.zip'
        if (Test-Path -LiteralPath $portable) { $ModelsFrom = $portable }
    }
    if ($ModelsFrom) { $build += @('--models-from', (Resolve-Path -LiteralPath $ModelsFrom).Path) }
    else { $build += '--models' }
    Invoke-Checked $python $build
    Invoke-RepoGit @('-C', $clone, 'add', '--all', '--', '.')
    & $git -C $clone diff --cached --quiet
    if ($LASTEXITCODE -gt 1) { throw 'Unable to inspect staged source.' }
    if ($LASTEXITCODE -eq 1) {
        $author = "$($account.id)+$($account.login)@users.noreply.github.com"
        Invoke-RepoGit @('-C', $clone, '-c', "user.name=$($account.login)", '-c', "user.email=$author",
                         'commit', '-m', "Publish Orbit Studio $tag")
    }
    $headId = Invoke-RepoGit @('-C', $clone, 'rev-parse', 'HEAD')
    $tagRef = "refs/tags/$tag"
    $remoteTag = Invoke-RepoGit @('-C', $clone, 'ls-remote', '--tags', 'origin', $tagRef, "$tagRef^{}")
    if ($remoteTag) {
        # The final line is the peeled commit for an annotated tag.
        $tagId = (@($remoteTag)[-1] -split '\s+')[0]
        if ($tagId -ne $headId) { throw "Remote tag $tag points to a different commit. It will be preserved." }
    }
    # Git rejects a non-fast-forward branch update or a concurrently created, different tag.
    $push = @('-C', $clone, 'push', '--atomic', 'origin', "HEAD:refs/heads/$branch")
    if (-not $remoteTag) { $push += "HEAD:$tagRef" }
    Invoke-RepoGit $push

    $release = Get-Release
    if (-not $release) {
        $notes = Join-Path $PSScriptRoot 'release_notes_v1.0.0.md'
        Invoke-Checked $gh @('release','create',$tag,'-R',$Repository,'--draft','--verify-tag',
                              '--title',"Orbit Studio $tag",'--notes-file',$notes)
        $release = Get-Release
    }
    if (-not $release -or $release.isPrerelease) { throw "Expected a stable release for $tag." }
    $assets = @('Install-OrbitStudio.pyz', 'my_filter-release.zip', 'my_filter-models.zip')
    foreach ($name in $assets) {
        if (-not (Get-AssetMatch $release $name)) {
            if (-not $release.isDraft) { throw "Asset $name is missing from an already published tag." }
            Invoke-Checked $gh @('release', 'upload', $tag, (Join-Path $dist $name), '-R', $Repository)
        }
    }
    $verified = Get-Release
    foreach ($name in $assets) {
        if (-not (Get-AssetMatch $verified $name)) { throw "Uploaded asset could not be verified: $name." }
    }
    if ($verified.isDraft) {
        Invoke-Checked $gh @('release', 'edit', $tag, '-R', $Repository, '--draft=false', '--verify-tag')
    }
    $published = Get-Release
    if (-not $published -or $published.isDraft) { throw 'GitHub did not confirm publication.' }
    Write-Output $published.url
}
finally {
    $env:PATH = $previousPath
    $env:GIT_TERMINAL_PROMPT = $previousPrompt
    if ($work -and (Test-Path -LiteralPath $work)) {
        $targetPath = (Resolve-Path -LiteralPath $work).Path
        $distPath = (Resolve-Path -LiteralPath $dist).Path
        if ((Split-Path $targetPath) -eq $distPath -and (Split-Path $targetPath -Leaf) -match '^publish-[0-9a-f]{32}$') {
            Remove-Item -LiteralPath $targetPath -Recurse -Force
        }
    }
}
